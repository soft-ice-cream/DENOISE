# Based on M. Aucejo, StructuralVibration.jl tutorial "From model to virtual measurement"
# https://maucejo.github.io/StructuralVibration.jl/tutorials/virtual_testing.html
using Random
import StructuralVibration as SV
function benchmark()
    sr = 8192
    block = SV.FFTParameters(sr, sr)
    b, h = 0.03, 0.01
    beam = SV.Beam(1.0, b*h, b*h^3/12, 210e9, 7850.0)
    omega, wavenumber = SV.modefreq(beam, sr/2)
    sense = SV.modeshape(beam, wavenumber, [0.2,0.5,0.7])
    drive = SV.modeshape(beam, wavenumber, [0.35])
    Random.seed!(1)
    tap = vec(SV.excitation(SV.Hammer(1.0,0.0,9.7,0.00005), block.t))
    amps = 80 .+ 40 .* rand(10)
    f = vcat([a .* tap for a in amps]...)
    ts = range(0.0,step=block.dt,length=length(f))
    q0 = (zeros(length(omega)), zeros(length(omega)))
    task = SV.ForcedModalTimeProblem(omega,sense,0.01,drive' * reshape(f,1,:),q0,ts)
    x = SV.solve(task).ddu
    u = SV.agwn(f,40.0,rst=false)
    y = SV.agwn(x,30.0,rst=false)
    @assert size(x)==(3,81920)
    @assert size(y)==size(x)
    println("SIMO Julia ",VERSION," StructuralVibration ",pkgversion(SV)," truth ",vec(omega)/(2*pi))
    for (k,a) in [("force",f),("noisyforce",u),("x",x),("y",y),("omega",omega),("shape",sense)]
        write(joinpath(ARGS[1],k*".bin"),collect(Float64,a))
    end
end
benchmark()
