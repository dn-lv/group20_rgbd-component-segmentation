"""Explicitly start a NEW train/evaluate/predict pipeline under nohup; never auto-runs."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]


def write_status(path,state):
    state['updated_at']=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2));temp.replace(path)
    lines=['RGB-D复现实验进度',json.dumps(state,ensure_ascii=False,indent=2)]
    log=state.get('log')
    if log and Path(log).exists():
        with Path(log).open('rb') as stream:
            stream.seek(max(0,Path(log).stat().st_size-6000));lines+=stream.read().decode(errors='replace').splitlines()[-6:]
    (ROOT/'outputs/latest_progress.txt').write_text('\n'.join(lines)+'\n')


def worker(args):
    run=Path(args.worker);status=run/'status.json'
    state=dict(state='running',stage='startup',pid=os.getpid(),physical_gpu=args.gpu,model=args.model,
               run_dir=str(run),data_root=str(args.data_root),completed=[])
    def step(name,purpose,command):
        log=run/(name+'.log');state.update(stage=name,log=str(log));write_status(status,state)
        start=time.monotonic()
        with log.open('w',buffering=1) as stream:
            stream.write('Purpose: '+purpose+'\nCommand: '+shlex.join(command)+'\n')
            child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            state['child_pid']=child.pid
            while child.poll() is None:
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:pass
                write_status(status,state)
            stream.write(f'\nExit: {child.returncode}; seconds: {time.monotonic()-start:.2f}\n')
            if child.returncode:raise RuntimeError(f'{name} failed; see {log}')
            stream.write('Result: completed successfully.\n')
        state['completed'].append(name);write_status(status,state)
    base=[sys.executable,str(ROOT/'tools/run.py')]
    common=['--model',args.model,'--data-root',str(args.data_root),'--gpu',str(args.gpu)]
    try:
        train=run/'training'
        validation_schedule = 'epochs 2/4/6' if args.model == 'baseline' else 'every epoch'
        step('01_train','New six-epoch reproduction from packaged initialization; parameter updates use train.json only; full validation at '+validation_schedule+'.',base+['train']+common+['--work-dir',str(train)])
        candidates=list(train.glob('best_coco_segm_mAP_s*.pth'))
        if len(candidates)!=1:raise RuntimeError(f'Expected one retained AP_s bestcheckpoint, found {len(candidates)}')
        best=candidates[0];state['checkpoint']=str(best)
        step('02_evaluate','Reload new bestcheckpoint and evaluate fullvalidation only.',base+['evaluate']+common+['--checkpoint',str(best),'--work-dir',str(run/'validation')])
        if (args.data_root/'test_images.json').is_file():
            prediction=run/f'{args.model}_test.csv'
            step('03_predict','Predict unlabeled test images only; no test score.',base+['predict']+common+['--checkpoint',str(best),'--output',str(prediction)])
            step('04_validate_csv','Check all testIDs, category,score,max100 and every compressedRLE.',[sys.executable,str(ROOT/'tools/validate_submission.py'),str(prediction),'--metadata',str(args.data_root/'test_images.json')])
            state['submission']=str(prediction)
        state.update(state='complete',stage='complete')
    except Exception as exc:
        state.update(state='failed',error=str(exc));(run/'failure.txt').write_text(traceback.format_exc())
    finally:write_status(status,state)
    return 0 if state['state']=='complete' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['baseline','improved'],required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=0,help='Explicit physical GPU index; defaults to GPU 0')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args();args.data_root=args.data_root.expanduser().resolve()
    if args.gpu<0:parser.error('GPU index must be nonnegative')
    for name in ['train','val']:
        if not (args.data_root/f'annotations/{name}.json').is_file():parser.error('Full train/val dataset required; examples cannot be used for training')
    if args.data_root==(ROOT/'examples').resolve():parser.error('Demo examples are validation data; training is forbidden')
    if args.worker:return worker(args)
    out=ROOT/'outputs'/args.model;out.mkdir(parents=True,exist_ok=True)
    lock=(out/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Check free memory without altering any existing GPU process.
    result=subprocess.run(['nvidia-smi','-i',str(args.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,capture_output=True)
    try:
        free_mib=int(result.stdout.strip()) if result.returncode==0 else None
    except ValueError:
        free_mib=None
    if free_mib is None or free_mib<20000:
        raise SystemExit('Selected GPU requires at least 20000 MiB free memory; no process or system changes made. '+result.stdout+result.stderr)
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    run=out/stamp;run.mkdir()
    env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(args.gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    command=['nohup',sys.executable,str(Path(__file__).resolve()),'--model',args.model,'--data-root',str(args.data_root),'--gpu',str(args.gpu),'--worker',str(run)]
    with (run/'nohup.log').open('a') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
    launch=dict(pid=process.pid,run_dir=str(run),mode='nohup + independent session',command=command)
    (out/'latest_launch.json').write_text(json.dumps(launch,indent=2));print(json.dumps(launch,indent=2))
    for _ in range(100):
        if process.poll() is not None:raise SystemExit('Worker exited; inspect '+str(run/'nohup.log'))
        if (run/'status.json').exists():print('Status confirmed:',run/'status.json');break
        time.sleep(.1)
    else:raise SystemExit('Startup not confirmed; inspect '+str(run/'nohup.log'))
    return 0


if __name__=='__main__':raise SystemExit(main())
