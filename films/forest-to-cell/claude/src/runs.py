"""python3 src/runs.py OUT WIDTH SPP: job lines (far half with group a, near half with group b) for the missing frames, 32 consecutive frames each, the riskiest places first (scale switch, dive, entering the leaf)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from path import frame_at
o, w, s = sys.argv[1:4]; D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SW = int(frame_at(.6)); J = []
e = [SW - 32 * k for k in range(SW // 32 + 1)][::-1]; e = [0] + [x for x in e if x > 8]
for a, b in list(zip(e, e[1:])) + [(a, min(a + 32, 960)) for a in range(SW, 960, 32)]: J.append((a, b))
risk = [SW - 1, SW, 230, 790, 660, 120, 900]; J.sort(key=lambda r: next((i for i, x in enumerate(risk) if r[0] <= x < r[1]), 99))
for a, b in J:
    F = [f for f in range(a, b) if not os.path.exists(f'{D}/{o}/{f:04d}.png')]
    if F: print(f"bash {D}/src/job.sh {o} {w} {s} {','.join(map(str, F)) if len(F) > 1 else F[0]} {'a' if a < SW else 'b'}")
