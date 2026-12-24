"""python3 src/jobs.py OUT WIDTH SPP [FRAMES_PER_JOB]: prints one job command per line for the frames still missing, spread over the whole film first."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from path import frame_at
o, w, s = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 40; SW = int(frame_at(.6)); D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = []
for a, b in ((0, SW), (SW, 960)):
    F = sorted((f for f in range(a, b) if not os.path.exists(f'{D}/{o}/{f:04d}.png')), key=lambda f: (-min(f & -f, 64) if f else -64, f)); k = -(-len(F) // n); J.append([F[i * n:(i + 1) * n] for i in range(k)])
P = [j for i in range(max(map(len, J))) for q in J if i < len(q) for j in [q[i]]]
for j in P: print(f"bash {D}/src/job.sh {o} {w} {s} {','.join(map(str, j))}")
