"""
Read-only label analysis: per-sensor distribution for the 11 ray-cast distances.

The 11 sensors are ray-cast distances to the nearest track border, fanning across
180 deg in front of the car (sensors_ray_casting.py: angles = linspace(0,pi,11)
+ heading - pi/2). So relative to the car's heading, sensor_i points at
-90 + 18*i degrees: sensor_0 = -90 deg (side), sensor_5 = 0 deg (straight ahead),
sensor_10 = +90 deg (other side). MAX_RAY_LEN = 200 m is returned when a ray hits
no border within range -> a "saturation" spike at max is a label-quality problem.

Prints per-sensor: mean, std, min, max, median, p99, and saturation fraction
(% of samples equal to the per-dim max). Run this to identify which sensor dims
are weakly observable / hard to regress from a single front-camera frame.
"""
import os, numpy as np

DATA_DIR = r"E:\ours4(tqc2)\phase1_data"
DROP = [12, 25]  # out_of_track, rl_point
KEPT_NAMES = [f'sensor_{i}' for i in range(11)] + ['gap'] + [f'LAC_{i}' for i in range(12)]
ANGLES = [f"{-90 + 18*i:+d}" for i in range(11)]

all_labs = []
for f in sorted(os.listdir(DATA_DIR)):
    if f.endswith('.npz') and f.startswith('phase1_v2_'):
        d = np.load(os.path.join(DATA_DIR, f))
        all_labs.append(d['labels'])
labels = np.concatenate(all_labs, axis=0)
keep = [i for i in range(labels.shape[1]) if i not in DROP]
labels = labels[:, keep]
print(f"total {labels.shape[0]} pairs, {labels.shape[1]} kept dims\n")

print(f"{'name':10s} {'angle':>6s} {'mean':>9s} {'std':>8s} {'min':>8s} {'max':>8s} "
      f"{'p50':>8s} {'p99':>8s} {'sat%':>6s}  {'zeros%':>7s}")
for i in range(11):
    d = labels[:, i]
    sat = (d == d.max()).mean() * 100
    z = (d == 0).mean() * 100
    print(f"{KEPT_NAMES[i]:10s} {ANGLES[i]:>6s} {d.mean():9.3f} {d.std():8.3f} {d.min():8.2f} "
          f"{d.max():8.2f} {np.percentile(d,50):8.2f} {np.percentile(d,99):8.2f} {sat:5.1f}%  {z:6.1f}%")

print()
for i in [11]:
    d = labels[:, i]
    print(f"{KEPT_NAMES[i]:10s} {'-':>6s} {d.mean():9.3f} {d.std():8.3f} {d.min():8.2f} "
          f"{d.max():8.2f} {np.percentile(d,50):8.2f} {np.percentile(d,99):8.2f} "
          f"{(d==d.max()).mean()*100:5.1f}%  {(d==0).mean()*100:6.1f}%")

lac = labels[:, 12:24]
print(f"\nLAC (12 dims): per-dim std mean={lac.std(axis=0).mean():.4f}, "
      f"range [{lac.min():.4f}, {lac.max():.4f}], zeros={(lac==0).mean()*100:.1f}%")
