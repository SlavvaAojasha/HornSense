"""Run LOCALLY only, with a joblib file you created or trust."""
import argparse
from pathlib import Path
import joblib
from model_io import dump_model

if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Convert a trusted HornSense joblib model to safe JSON.')
    p.add_argument('source',nargs='?',default='model.joblib')
    p.add_argument('destination',nargs='?',default='model.json')
    a=p.parse_args()
    Path(a.destination).write_bytes(dump_model(joblib.load(a.source)))
    print(f'Saved {a.destination}')
