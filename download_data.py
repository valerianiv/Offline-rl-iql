import argparse
import os
import urllib.request

BASE = "http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/"

parser = argparse.ArgumentParser()
parser.add_argument("--env", default="hopper-medium-v2")
parser.add_argument("--out", default="data")
args = parser.parse_args()

# hopper-medium-v2 -> hopper_medium-v2.hdf5
name, rest = args.env.split("-", 1)
fname = f"{name}_{rest.replace('-v2', '').replace('-', '_')}-v2.hdf5"
os.makedirs(args.out, exist_ok=True)
path = os.path.join(args.out, fname)

if os.path.exists(path):
    print("already downloaded:", path)
else:
    print("downloading", BASE + fname)
    urllib.request.urlretrieve(BASE + fname, path)
    print("saved to", path, os.path.getsize(path) // 2**20, "MB")
