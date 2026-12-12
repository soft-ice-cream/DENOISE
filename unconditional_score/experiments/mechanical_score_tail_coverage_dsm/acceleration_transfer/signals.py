"""Paired displacement and acceleration from the frozen mechanical generator."""

from collections import Counter
from functools import cached_property
import json
import math
import time

from experiment import (ACQ, BAND, BASE_LIBRARY, DOMAINS, FAMILIES, FREQ, FS, HISTORICAL, N, PLAN,
                        SCALE_X, arrays, check_seal, digest, np, read, require, rng, seal, write_json,
                        write_npz)
from force_forward import Acquisition
from scipy.integrate import solve_ivp
from scipy.signal import fftconvolve, upfirdn
from numpy.lib.stride_tricks import sliding_window_view

DURATION = PLAN["contact_seconds"]
FAMILIES_CAL = dict(PLAN["calibration"])


class PhysicalResponse:
    def __init__(self, high=None):
        self.acq = Acquisition(ACQ, high_hz=high)
        self.high = self.acq.high
        self.delay = self.acq.delay
        self.fir = self.acq.fir
        self.spacing = self.acq.step
        self.first_free = math.ceil(FS * (DURATION + self.acq.half))
        self.lags = np.arange(-self.delay, self.delay+1)/self.high
        self.early = np.arange(-self.delay, (self.first_free-1)*self.spacing+self.delay+1)/self.high
        self.tail = np.arange(self.first_free, N)/FS
        f = self.acq.actual_force(1., DURATION, 0.)
        self.force_times = (f.first+np.arange(len(f.areas)))/self.high
        self.force_areas = f.areas
        measured = np.convolve(self.force_areas, self.fir)
        time_axis = self.force_times[0]+self.lags[0]+np.arange(len(measured))/self.high
        self.force_spectrum = np.exp(-2j*np.pi*FREQ[:, None]*time_axis) @ measured
        self.force_mask = BAND & (abs(self.force_spectrum) >= 0.1*max(abs(self.force_spectrum[BAND])))

    @staticmethod
    def state(poles, times):
        """Integral of exp(p*(t-s)) against the unit-area half-sine pulse."""
        phases = np.clip(times, 0., DURATION)
        rate = np.pi/DURATION
        plus, minus = 1j*rate-poles, -1j*rate-poles
        plus_area = np.expm1(plus[:, None]*phases)/plus[:, None]
        minus_area = np.expm1(minus[:, None]*phases)/minus[:, None]
        return (rate/(4j))*np.exp(poles[:, None]*times)*(plus_area-minus_area)

    @cached_property
    def early_force(self):
        force = self.acq.ideal_sampled_pulse(self.early, 1., DURATION, 0.)
        return sliding_window_view(force, len(self.fir))[::self.spacing] @ self.fir

    def unit_modes(self, f, zeta):
        """Evaluates the FIR exactly on the high-rate contact and modal tail."""
        f, zeta = np.asarray(f, dtype=float).reshape(-1), np.asarray(zeta, dtype=float).reshape(-1)
        omega = 2*np.pi*f
        wd = omega*np.sqrt(1-zeta*zeta)
        poles = -omega*zeta+1j*wd
        contact = self.state(poles, self.early)
        early = fftconvolve(contact, self.fir[None, :], mode="valid", axes=-1)[:, ::self.spacing]
        transfer = np.exp(poles[:, None]*self.lags) @ self.fir
        tail = self.state(poles, self.tail)*transfer[:, None]
        combined = np.concatenate((early, tail), axis=1)
        displacement = combined.imag/wd[:, None]
        acceleration = (poles[:, None]**2*combined).imag/wd[:, None]
        acceleration[:, :self.first_free] += self.early_force
        require(displacement.shape == acceleration.shape == (len(f), N), "Acquisition length mismatch")
        return displacement, acceleration

    def ideal_responses(self, f, zeta, residues, impulse):
        x, a = self.unit_modes(f, zeta)
        factors = np.asarray(residues, dtype=float)[:, None]*impulse
        return np.stack((x*factors, a*factors))

    def independent_state(self, f, zeta, q, impulse, generator_gain):
        """Integrate M,C,K in the physical coordinates, then propagate the free state."""
        mass = 1+.2*np.arange(len(f))
        root = np.sqrt(mass)
        natural = 2*np.pi*f
        alpha = natural*zeta
        wd = natural*np.sqrt(1-zeta*zeta)
        transform = root[:, None]*q
        damping = (transform*(2*alpha)) @ transform.T
        stiffness = (transform*natural**2) @ transform.T
        b = np.eye(len(f))[-1]
        def rhs(t, state):
            x, v = state.reshape(2, len(f))
            force = self.acq.ideal_sampled_pulse(t, impulse, DURATION, 0.)
            return np.r_[v, np.linalg.solve(np.diag(mass), b*force-damping@v-stiffness@x)]
        sol = solve_ivp(rhs, (0., DURATION), np.zeros(2*len(f)), method="DOP853",
                        rtol=2e-13, atol=1e-14, max_step=DURATION/64, dense_output=True)
        require(sol.success, "Independent physical ODE failed")
        pad = (-self.delay) % self.spacing
        hi_start = -self.delay-pad
        t = np.arange(hi_start, (N-1)*self.spacing+self.delay+1)/self.high
        states = np.zeros((2, len(f), len(t)))
        early = (t >= 0.) & (t <= DURATION)
        states[:, :, early] = sol.sol(t[early]).reshape(2, len(f), -1)
        x_end, v_end = sol.y[:, -1].reshape(2, len(f))
        x_end, v_end = transform.T@x_end, transform.T@v_end
        tail = t > DURATION
        age = t[tail]-DURATION
        expn = np.exp(-alpha[:, None]*age)
        phi = np.outer(wd, age)
        c, s = np.cos(phi), np.sin(phi)
        sine = (v_end+alpha*x_end)/wd
        x_tail = expn*(x_end[:, None]*c+sine[:, None]*s)
        v_tail = -alpha[:, None]*x_tail + expn*wd[:, None]*(sine[:, None]*c-x_end[:, None]*s)
        to_phys = q/root[:, None]
        states[0][:, tail] = to_phys@x_tail
        states[1][:, tail] = to_phys@v_tail
        x, v = states
        force = self.acq.ideal_sampled_pulse(t, impulse, DURATION, 0.)
        accel = np.linalg.solve(np.diag(mass), b[:, None]*force-damping@v-stiffness@x)
        streams = generator_gain*np.stack((x[0], accel[0]))
        filtered = upfirdn(self.fir, streams, down=self.spacing, axis=-1)
        offset = (self.delay-hi_start)
        # Pad the FIR when the left boundary is off the decimation lattice.
        front = (-offset) % self.spacing
        if front:
            filtered = upfirdn(np.pad(self.fir, (front, 0)), streams, down=self.spacing, axis=-1)
        left = (offset+front)//self.spacing
        return filtered[:, left:left+N]

    def support_records(self):
        return dict(high_hz=self.high, sample_rate_hz=FS, length=N, contact_seconds=DURATION,
                    free_start_samples=self.first_free, free_start_seconds=self.first_free/FS,
                    fir_delay_seconds=self.acq.half, fir_length=len(self.fir),
                    area_error=float(abs(self.force_areas.sum()-1.)),
                    force_eligible_lines=int(self.force_mask.sum()), band_lines=int(BAND.sum()),
                    coordinate="simulation mass, impulse and engine output gain, no absolute sensor calibration",
                    phase="absolute time, output rectangular 0-4 s, known force including centered FIR prehistory")


def relative(actual, reference):
    en = np.linalg.norm(reference)
    return float(np.linalg.norm(actual-reference)/en) if en else None


def generation_controls(acq, gen):
    with_ref = PhysicalResponse(ACQ["reference_hz"])
    cases = (
        ("collocated_single", [64.3], [0.017], [[1.]], 1.1),
        ("cross_channel_double", [38.7, 148.52263], [.011, .0066],
         [[.6, -.8], [.8, .6]], -.73),
    )
    results = {}
    for label, f, zeta, q, impulse in cases:
        f, zeta, q = map(np.asarray, (f, zeta, q))
        mass = 1+.2*np.arange(len(f))
        residues = q[0]*q[-1]/np.sqrt(mass[-1]*mass[0])
        a = acq.ideal_responses(f, zeta, residues*gen.G, impulse).sum(axis=1)
        exact = acq.independent_state(f, zeta, q, impulse, gen.G)
        fine = with_ref.ideal_responses(f, zeta, residues*gen.G, impulse).sum(axis=1)
        fa = np.fft.rfft(a)[:, acq.force_mask]/(FS*impulse*acq.force_spectrum[acq.force_mask])
        fe = np.fft.rfft(exact)[:, acq.force_mask]/(FS*impulse*acq.force_spectrum[acq.force_mask])
        ff = np.fft.rfft(fine)[:, acq.force_mask]/(FS*impulse*with_ref.force_spectrum[acq.force_mask])
        freq = FREQ[acq.force_mask]
        omega, w = 2*np.pi*f, 2*np.pi*freq
        theory = np.sum(residues[None, :]/(omega**2-w[:, None]**2
                            +2j*w[:, None]*omega*zeta), axis=1)*gen.G
        theory = np.stack((theory, -w**2*theory))
        initial = slice(None, acq.first_free)
        control = dict(relative_to_state_ode=[relative(x, y) for x, y in zip(a, exact, strict=True)],
                       contact_relative_to_state_ode=[relative(x[initial], y[initial])
                                                       for x, y in zip(a, exact, strict=True)],
                       contact_max_absolute_error=np.max(abs(a[:, initial]-exact[:, initial]), axis=1).tolist(),
                       relative_to_finer_grid=[relative(x, y) for x, y in zip(a, fine, strict=True)],
                       frf_relative_to_state_ode=[relative(x, y) for x, y in zip(fa, fe, strict=True)],
                       frf_relative_to_finer_grid=[relative(x, y) for x, y in zip(fa, ff, strict=True)],
                       finite_window_frf_relative_to_unwindowed_theory=[relative(x, y) for x, y in zip(fa, theory, strict=True)],
                       mechanical_direct_term=float(residues.sum()*gen.G),
                       checks="x and a in that order")
        results[label] = control
    return dict(acquisition=acq.support_records(), controls=results,
                passed=all(max(v["relative_to_state_ode"]+v["relative_to_finer_grid"]) < .001 and
                           max(v["frf_relative_to_state_ode"]+v["frf_relative_to_finer_grid"]) < .01
                           for v in results.values()))


class Panels:
    def __init__(self, acq, gen, entry):
        from study_common import identity
        self.parent_hash = identity
        self.acq = acq
        self.gen = gen
        self.law = gen.Law()
        self.history = set(arrays(HISTORICAL)["geometry_sha256"].tolist())
        self.historical_counts = {"archived_parent_index": len(self.history)}
        seen_base = 0
        for line in (BASE_LIBRARY/"train.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.history.add(identity(np.asarray(row["f_hz"]), np.asarray(row["zeta"]), np.asarray(row["Q"])))
            seen_base += 1
        historical = arrays(BASE_LIBRARY/"train.npz")["x"]
        require(seen_base == len(historical) == entry["count"] and
                digest(historical) == entry["clean_array_sha256"], "Historical library identity mismatch")
        self.historical_counts["base_train"] = seen_base
        self.displacement_median_rms = float(np.median(np.sqrt(np.mean(historical.astype(float)**2, axis=1))))
        self.used = set()

    def isolated_peaks(self, a_modes):
        spectrum = np.fft.rfft(a_modes, axis=-1)[..., self.acq.force_mask]
        return np.max(abs(spectrum/(FS*self.acq.force_spectrum[self.acq.force_mask])), axis=-1)

    def flags(self, f, zeta, counts):
        labels = np.full(len(f), "other", dtype="<U10")
        n2 = np.flatnonzero(counts == 2)
        labels[counts == 1] = "singleton"
        damping_frequency = f[n2, :2]*np.sqrt(1-zeta[n2, :2]**2)
        gap = abs(np.diff(damping_frequency, axis=1))[:, 0]
        labels[n2[(gap >= 1.) & (gap <= 4.)]] = "near"
        separate = n2[gap > 4.]
        ratio = np.full(len(f), np.nan)
        # For two physical modes the magnitudes of cross-channel residues are equal.
        # Peak comparisons can therefore be made with both residues set to one.
        for selected in np.array_split(separate, max(1, math.ceil(len(separate)/48))):
            if not len(selected):
                continue
            _, a = self.acq.unit_modes(f[selected, :2], zeta[selected, :2])
            peaks = self.isolated_peaks(a).reshape(-1, 2)
            ratio[selected] = peaks.min(axis=1)/peaks.max(axis=1)
        labels[separate[ratio[separate] > .2]] = "separated"
        labels[separate[(ratio[separate] >= .05) & (ratio[separate] <= .2)]] = "weak"
        labels[separate[ratio[separate] < .05]] = "below_weak"
        return labels, ratio

    def eligible(self):
        """Prospective audit of natural support, using no observed noisy response."""
        result = {}
        for j, branch in enumerate(PLAN["branches"]):
            source = self.law.local if branch == "local" else self.law.global_law
            structural = rng("eligibility", j)
            counts = Counter()
            used = 0
            cap = PLAN["proposal_cap_per_branch"]
            limited = False
            for start in range(0, cap, PLAN["proposal_block"]):
                s = source.theta(structural, min(cap-start, PLAN["proposal_block"]))
                labels, _ = self.flags(s["f"], s["zeta"], s["mode_count"])
                used += len(labels)
                counts.update(str(v) for v in labels)
                if all(counts[family] >= 100 for family in FAMILIES):
                    limited = True
                    break
            result[branch] = dict(tested=used, counts=dict(counts), hit_target_early=limited)
        return result

    def add_use(self, metadata):
        ids = {row["parent_hash"] for row in metadata}
        require(len(ids) == len(metadata) and not ids.intersection(self.history|self.used),
                "Parent identity collides with another use")
        self.used.update(ids)

    def make_rows(self, out, stream, quotas, *, natural=False, training=False, offset=0):
        if (out/"SEAL.json").exists():
            check_seal(out)
            data, metadata = arrays(out/"clean.npz"), read(out/"parents.json")
            self.add_use(metadata)
            return data, metadata
        started = time.monotonic()
        accepted, waveforms, parts, audit = [], [], [], {}
        for j, branch in enumerate(PLAN["branches"]):
            site = self.law.local if branch == "local" else self.law.global_law
            shape, orientation, impulse, amplitude = (rng(stream, j, k, offset) for k in range(4))
            need = dict(quotas[j])
            caps = dict(need)
            enrolled, candidates = Counter(), Counter()
            tried = 0
            cap = PLAN["proposal_cap_per_branch"]
            for start in range(0, cap, PLAN["proposal_block"]):
                if not any(need.values()):
                    break
                sample = site.theta(shape, min(cap-start, PLAN["proposal_block"]))
                m = sample["mode_count"]
                labels = (np.full(len(m), "natural") if natural else
                          self.flags(sample["f"], sample["zeta"], m)[0])
                for k, label in enumerate(labels):
                    tried += 1
                    label = str(label)
                    candidates[label] += 1
                    if not need.get(label, 0):
                        continue
                    size = int(m[k])
                    f, zeta = sample["f"][k, :size], sample["zeta"][k, :size]
                    q, r = np.linalg.qr(orientation.standard_normal((size, size)))
                    q *= np.where(np.diag(r) < 0., -1., 1.)
                    identity = self.parent_hash(f, zeta, q)
                    require(identity not in self.used and identity not in self.history, "Duplicate generated father")
                    self.used.add(identity)
                    J = float(self.gen.drawJ(impulse, 1)[0])
                    gain = float(np.exp(amplitude.uniform(np.log(.125), np.log(8.)))) if amplitude.random() < .25 else 1.
                    mass = 1+.2*np.arange(size)
                    beta, gamma = q[-1]/np.sqrt(mass[-1]), q[0]
                    poles = f*np.sqrt(1-zeta*zeta)
                    increment = J*gain
                    components = self.acq.ideal_responses(f, zeta, self.gen.G*beta*gamma, increment)
                    summed = components.sum(axis=1)
                    peaks = np.stack([self.isolated_peaks(v) for v in components])
                    weak_index = np.argmin(peaks, axis=1)
                    peak_ratio = peaks.min(axis=1)/peaks.max(axis=1)
                    if label in ("separated", "weak"):
                        require((.05 <= peak_ratio[1] <= .2) == (label == "weak"),
                                "Two actual modal waveforms disagree with enrollment ratio")
                    onset_fraction = np.sum(components[:, :, :self.acq.first_free]**2, axis=-1)/np.sum(components**2, axis=-1)
                    sample_id = f"{stream}-{offset}-{branch[0]}-{len(accepted):05d}"
                    metadata = dict(id=sample_id, parent_hash=identity, branch=branch, family=label,
                                    f_hz=f.tolist(), fd_hz=poles.tolist(), zeta=zeta.tolist(),
                                    decay=(2*np.pi*f*zeta).tolist(), Q=q.tolist(), mass=mass.tolist(),
                                    beta=beta.tolist(), gamma=gamma.tolist(), J=J, global_gain=gain,
                                    effective_impulse=increment, engine_output_gain=float(self.gen.G),
                                    modes=size, weak_index=weak_index.tolist(), mode_peaks=peaks.tolist(),
                                    isolated_ratio=peak_ratio.tolist(), early_mode_energy_fraction=onset_fraction.tolist(),
                                    latent={name: np.asarray(v[k]).tolist() for name, v in sample.items()})
                    if training:
                        w = summed[1].astype(np.float32)
                    else:
                        w = summed.astype(np.float32)
                        parts.append(np.pad(components.astype(np.float32), ((0, 0), (0, 6-size), (0, 0))))
                    require(np.isfinite(w).all() and np.any(w), "Invalid response")
                    metadata["clean_sha256"] = digest(w)
                    accepted.append(metadata)
                    waveforms.append(w)
                    need[label] -= 1
                    enrolled[label] += 1
                    if not any(need.values()):
                        break
            audit[branch] = dict(requested=caps, accepted=dict(enrolled), remaining=need,
                                 attempted=tried, occurrences=dict(candidates))
        require(bool(accepted), f"{stream} has no eligible parent")
        data = dict(id=np.array([row["id"] for row in accepted]), clean=np.stack(waveforms))
        if not training:
            data["components"] = np.stack(parts)
            data["unit_force_spectrum"] = self.acq.force_spectrum
        write_json(out/"parents.json", accepted)
        write_npz(out/"clean.npz", **data)
        seal(out, ("clean.npz", "parents.json"), stream=stream, offset=offset, parents=len(accepted), proposal_audit=audit,
             historical_parents_checked=self.historical_counts, seconds=time.monotonic()-started)
        return data, accepted


def quotas(eligible, counts):
    result = [{}, {}]
    for family, count in counts.items():
        good = [i for i, b in enumerate(PLAN["branches"]) if eligible[b]["counts"].get(family, 0)]
        for k, i in enumerate(good):
            result[i][family] = count//len(good)+int(k < count % len(good))
    return result


def freeze_scale(out, panel, acq):
    clean, metadata = panel.make_rows(out, "scale", ({"natural": 128},)*2, natural=True)
    a = clean["clean"][:, 1].astype(float)
    rms_a = float(np.median(np.sqrt(np.mean(a*a, axis=-1))))
    scale_a = rms_a/panel.displacement_median_rms
    require(len(metadata) == PLAN["scale_parents"] and np.isfinite(scale_a) and scale_a > 0., "Bad acceleration scale")
    result = dict(x=SCALE_X, a=scale_a, acceleration_calibration_median_rms=rms_a,
                  original_displacement_train_normalized_median_rms=panel.displacement_median_rms,
                  calibration_seal_sha256=read(out/"SEAL.json")["files"], units=acq.support_records()["coordinate"])
    write_json(out/"SCALE.json", result)
    return result


def make_observations(folder, source_groups, tag, scales, *, calibrate=False, snrs=None, replicas=None):
    if (folder/"SEAL.json").exists():
        check_seal(folder)
        return arrays(folder/"inputs.npz"), read(folder/"responses.json")
    responses, metadata = [], []
    for use, clean, rows in source_groups:
        for i, parent in enumerate(rows):
            full = clean["clean"][i]
            take = lambda j: digest(clean["components"][i, j, :parent["modes"]])
            manifest = dict(parent, component_sha256=[take(j) for j in range(len(DOMAINS))],
                            use=use, noise_reference_rms=np.sqrt(np.mean(full.astype(float)**2, axis=-1)).tolist())
            if not calibrate or parent["modes"] == 1:
                metadata.append(dict(manifest, state="positive"))
                responses.append(full)
            if parent["modes"] == 2 and (use in ("primary", "calibration")):
                off = np.stack([clean["components"][i, j, 1-parent["weak_index"][j]] for j in range(len(DOMAINS))])
                add_back = np.stack([clean["components"][i, j, parent["weak_index"][j]] for j in range(len(DOMAINS))])
                require(relative(off.astype(float)+add_back, full) < 2e-7, "Mode removal doesn't close")
                metadata.append(dict(manifest, state="drop"))
                responses.append(off)
    snrs = PLAN["snr_db"] if snrs is None else snrs
    replicas = (1 if calibrate else PLAN["replicas"]) if replicas is None else replicas
    all_signals, all_noise, sigma, tau, qkeys, observations, snr_values = [], [], [], [], [], [], []
    parent_lookup = {parent: j for j, parent in enumerate(dict.fromkeys(row["id"] for row in metadata))}
    proposed = np.asarray([scales[d] for d in DOMAINS])
    for j, (row, wave) in enumerate(zip(metadata, responses, strict=True)):
        base = np.asarray(row["noise_reference_rms"])
        for s in snrs:
            noise_physical = base*10**(-s/20)
            for rep in range(replicas):
                noise = rng(tag, 20, parent_lookup[row["id"]], int(s), rep).standard_normal(N, dtype=np.float32)
                scale = (noise_physical/proposed).astype(np.float32)
                noisy = (wave/proposed[:, None]).astype(np.float32)+scale[:, None]*noise
                qkeys.append(f'{row["id"]}/{row["state"]}/{s}/{rep}')
                all_signals.append(noisy)
                sigma.append(scale)
                tau.append(scale.astype(float)*proposed)
                all_noise.append(noise)
                observations.append((j, int(s), rep))
                snr_values.append((20*np.log10(np.sqrt(np.mean(wave.astype(float)**2, axis=-1))/
                                              (np.asarray(tau[-1])*np.sqrt(np.mean(noise.astype(float)**2))))).tolist())
        row["response_sha256"] = digest(wave)
    data = dict(noisy=np.stack(all_signals), sigma=np.stack(sigma), tau=np.stack(tau), clean=np.stack(responses),
                epsilon=np.stack(all_noise), query_id=np.asarray(qkeys),
                query=np.asarray(observations), realized_snr=np.asarray(snr_values),
                response_id=np.asarray([row["id"] for row in metadata]),
                unit_force_spectrum=source_groups[0][1]["unit_force_spectrum"])
    low, high = PLAN["sigma_limits"]
    data["valid"] = (data["sigma"] >= np.float32(low)) & (data["sigma"] <= np.float32(high))
    require(np.isfinite(data["noisy"]).all() and len(set(qkeys)) == len(qkeys), "Invalid observations")
    write_json(folder/"responses.json", metadata)
    write_npz(folder/"inputs.npz", **data)
    seal(folder, ("inputs.npz", "responses.json"), uses=[use for use, _, _ in source_groups],
         query_ids=len(qkeys), source_parents=len(parent_lookup), response_count=len(metadata),
         snrs=snrs, replicas=replicas, environment="independent PCG64 noises across parents, SNR, replicas")
    return data, metadata
