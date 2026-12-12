import numpy as np

DIRECTIONS = ('dominant_amplitude', 'phase_quadrature', 'weak_mode',
              'near_pair_difference', 'slow_decay')


def error_metrics(e, basis=None):
    result = dict(q_mse=float(np.mean(e**2)), q_rms=float(np.sqrt(np.mean(e**2))),
                  q_signed_mean=float(np.mean(e)), q_max_abs=float(np.max(abs(e))))
    if basis is not None:
        coords = e @ basis
        residual = e - coords @ basis.T
        result.update({f'{key}_signed': float(v) for key, v in zip(DIRECTIONS, coords, strict=True)})
        result['orthogonal_complement_rms'] = float(np.linalg.norm(residual) / np.sqrt(len(e) - len(coords)))
    return result


def comparison(pred, true, sigma, eta, basis):
    e = pred - true
    score = error_metrics(e)
    zero = float(np.mean(true**2))
    rms_error_range = (max(0., np.linalg.norm(e) - eta), np.linalg.norm(e) + eta)
    score.update(q_zero_mse=zero, q_relative_mse=score['q_mse']/zero if zero > 0 else None,
                 q_cosine=float(pred @ true / (np.linalg.norm(pred) * np.linalg.norm(true)))
                 if min(np.linalg.norm(pred), np.linalg.norm(true)) > 0 else None,
                 d_rms=sigma * score['q_rms'], reference_q_eta_l2=eta,
                 q_mse_numerical_lo=float(rms_error_range[0]**2/len(e)),
                 q_mse_numerical_hi=float(rms_error_range[1]**2/len(e)))
    for b, v in enumerate(basis):
        score.update({f'bank{b}_{k}': value for k, value in error_metrics(e, v).items()
                      if not k.startswith('q_')})
        score.update({f'bank{b}_{key}_reference_eta':eta for key in DIRECTIONS})
        score[f'bank{b}_orthogonal_complement_reference_eta_rms'] = eta / np.sqrt(len(e) - v.shape[1])
    return score
