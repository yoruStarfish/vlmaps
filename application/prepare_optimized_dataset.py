"""Create a separate RGB-D dataset using the final saved optimized poses."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vlmaps.utils.pose_snapshot import prepare_optimized_dataset

def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=root/'dataset')
    parser.add_argument('--database',type=Path,default=root/'dataset_visual_slam/rtabmap_rgbd_wheel.db')
    parser.add_argument('--output-data',type=Path,default=root/'dataset_optimized')
    args=parser.parse_args()
    print(json.dumps(prepare_optimized_dataset(args.data,args.database,args.output_data),indent=2))

if __name__=='__main__': main()
