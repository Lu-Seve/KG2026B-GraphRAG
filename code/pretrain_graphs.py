"""One DistMult implementation/configuration for full and all refined graphs."""
from pathlib import Path
import argparse,sys
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/upstream'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--graph',required=True,choices=['full','NACC','ADNI','AIBL','PPMI']);p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    from clinicalKG.PrimeKGL.full_primekg import train_full_primekg,plot_loss
    out=ROOT/'graphs'/('full_primekg' if args.graph=='full' else 'refined/'+args.graph)
    raw=out/('kg.csv' if args.graph=='full' else 'edges.csv')
    result=train_full_primekg(raw_kg=raw,output_dir=out,epochs=50,batch_size=512,embed_dim=128,lr=.005,seed=2026,resume=args.resume)
    plot_loss(out)
    print(result)
if __name__=='__main__': main()

