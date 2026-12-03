"""Train on an extracted UrbanSound8K folder without opening Streamlit."""
import argparse
from pathlib import Path
from core import train
from model_io import dump_model

if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Train HornSense on UrbanSound8K.')
    p.add_argument('dataset',help='Path to the extracted UrbanSound8K directory')
    args=p.parse_args()
    model,ev=train(Path(args.dataset),lambda fraction,message:print(f'{fraction:.0%}  {message}',flush=True))
    Path('model.json').write_bytes(dump_model(model))
    ev.to_csv('evaluasi.csv',index=False)
    print('Saved model.json and evaluasi.csv. Upload them in Latih Model.')
