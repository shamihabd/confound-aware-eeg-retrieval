"""Command-line interface. Run `python -m jamia_eeg.cli --help`."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from . import within,ridge,matching,loso
from .report import verify

SUBJECTS=['YAC','YAG','YAK','YDG','YDR','YFR','YFS','YHS','YIS',
          'YLS','YMD','YMS','YRH','YRK','YRP','YSD','YSL','YTL']

def chosen(value,universe):
    if value.upper()=='ALL':return list(universe)
    selected=[s.strip() for s in value.split(',') if s.strip()]
    unknown=set(selected)-set(universe)
    if unknown:raise ValueError(f'Unknown subjects: {sorted(unknown)}')
    return selected

def seeds(value):
    return [int(v) for v in value.split(',') if v.strip()]

def root_parser():
    p=argparse.ArgumentParser(description='Confound-aware ZuCo2 EEG-to-sentence reproduction')
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('verify',help='Verify manuscript numbers from completed aggregate CSVs')
    s.add_argument('--results',default='reference_results')
    def add_subjects(t):
        t.add_argument('--subjects',default='ALL');t.add_argument('--seeds',default='0,1,2,3,4')
        t.add_argument('--max-new',type=int,default=90)
    s=sub.add_parser('paper-tables-figures',help='Recreate numeric tables and five figures from aggregates')
    s.add_argument('--results',default='reference_results');s.add_argument('--out',default='outputs/paper')
    s=sub.add_parser('train-within',help='Train 18 x 5 sentence-disjoint EEGNet-BN runs')
    s.add_argument('--zuco2',required=True);s.add_argument('--out',required=True);s.add_argument('--pilot-dir')
    add_subjects(s)
    s=sub.add_parser('train-loso',help='Train original 17-participant LOSO models (GPU)')
    s.add_argument('--zuco2',required=True);s.add_argument('--within',required=True)
    s.add_argument('--cache',required=True);s.add_argument('--out',required=True);s.add_argument('--pilot-dir')
    s.add_argument('--precision',choices=['fp32','bf16'],default='fp32');s.add_argument('--held-out',default='ALL')
    s.add_argument('--seed',type=int,default=0)
    s=sub.add_parser('ridge',help='Run fair spectral Ridge comparisons')
    s.add_argument('--zuco2',required=True);s.add_argument('--within',required=True)
    s.add_argument('--pilot-dir');s.add_argument('--out',required=True);add_subjects(s)
    s=sub.add_parser('matching',help='Run 10-candidate matching on frozen EEGNet matrices')
    s.add_argument('--within',required=True);s.add_argument('--pilot-dir');s.add_argument('--out',required=True)
    add_subjects(s)
    s=sub.add_parser('matched-loso',help='Re-score frozen LOSO scores with equal candidate banks')
    s.add_argument('--within',required=True);s.add_argument('--pilot-dir');s.add_argument('--loso-root',required=True)
    s.add_argument('--out',required=True);s.add_argument('--subjects',default='ALL')
    return p

def main():
    args=root_parser().parse_args()
    if args.command=='verify':
        results,errors=verify(args.results)
        for key,value in results.items():print(f'{key}: {value}')
        if errors:
            for err in errors:print('FAILED:',err)
            raise SystemExit(1)
        print('PASS: all 16 manuscript-value checks agree after rounding')
        return
    if args.command=='paper-tables-figures':
        from .figures import make_tables,make_figures
        make_tables(args.results,args.out);make_figures(args.results,args.out)
        print('Saved four tables and five figures to',args.out);return
    if args.command=='train-within':
        available=within.configure(args.zuco2,args.out)
        selected=chosen(args.subjects,available)
        count=0
        for subject in selected:
            missing=[s for s in seeds(args.seeds) if not (within.OUT_ROOT/'runs'/subject/f'seed{s}'/'run_metrics.json').exists()]
            if args.pilot_dir and subject=='YAC':
                missing=[s for s in missing if not (s==0 and (Path(args.pilot_dir)/'pilot_metrics.json').is_file())]
            if not missing:continue
            meta=within.build_subject_meta(subject)
            x,m=within.load_subject_eeg(subject,meta)
            y=within.target_embeddings(subject,meta)
            for seed in missing:
                within.run_subject_seed(subject,seed,meta,x,m,y)
                count+=1
                if count>=args.max_new:break
            if count>=args.max_new:break
        print('New within runs:',count)
        return
    if args.command=='train-loso':
        from .loso_train import prepare_cache,train_fold
        available=within.configure(args.zuco2,Path(args.within).resolve())
        selected=chosen(args.held_out,available)
        if len(available)!=18:raise ValueError('Expected exactly 18 ZuCo2 participant folders')
        for s in available:prepare_cache(s,args.zuco2,args.within,args.cache,args.pilot_dir)
        for held in selected:train_fold(held,available,args.cache,args.out,args.precision,args.seed)
        return
    if args.command=='ridge':
        ridge.configure(args.zuco2,args.within,args.pilot_dir,args.out)
        selected=chosen(args.subjects,SUBJECTS);count=0
        for subject in selected:
            pending=[s for s in seeds(args.seeds) if not (ridge.OUT/'runs'/subject/f'seed{s}'/'task11_run_metrics.json').exists()]
            if not pending:continue
            catalog=ridge.load_catalog(subject)
            x,details=ridge.load_or_extract_features(subject,catalog)
            targets=ridge.cached_sbert_targets(subject,catalog)
            for seed in pending:
                ridge.run_one(subject,seed,catalog,x,targets,details);count+=1
                if count>=args.max_new:break
            if count>=args.max_new:break
        print('New Ridge comparisons:',count)
        return
    if args.command=='matching':
        matching.configure(args.within,args.pilot_dir,args.out)
        selected=chosen(args.subjects,SUBJECTS);count=0
        for subject in selected:
            for seed in seeds(args.seeds):
                if matching.process_one(subject,seed):count+=1
                if count>=args.max_new:break
            if count>=args.max_new:break
        print('New matching comparisons:',count)
        return
    if args.command=='matched-loso':
        loso.configure(args.within,args.pilot_dir,args.loso_root,args.out)
        for subject in chosen(args.subjects,SUBJECTS):
            if (loso.OUTPUT/'runs'/subject/'completed.json').exists():
                print('Skipping',subject);continue
            loso.evaluate_subject(subject)
        return

if __name__=='__main__':main()
