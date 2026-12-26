"""Диагностическое запоминание 8 кадров. Это НЕ оценка обобщения."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import time
import torch
from train_cardiacudc import ROOT, ReviewedDataset, UNet, ForegroundSegmentationLoss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--image-size",type=int,default=128)
    p.add_argument("--frames",type=int,default=8)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--background-weight",type=float,default=.1)
    p.add_argument("--data",type=Path,default=Path.home()/"Echo Ai"/"dataset"/"cardiacUDC_reviewed")
    p.add_argument("--checkpoint",type=Path,required=True, help="Явный путь к бинарному checkpoint")
    args=p.parse_args()
    if min(args.steps,args.frames,args.threads)<1 or args.image_size<16 or args.lr<=0:
        p.error("Некорректные параметры")
    torch.set_num_threads(args.threads);torch.manual_seed(42)
    ds=ReviewedDataset(args.data,"training",args.image_size)
    ids=list(range(len(ds)));random.Random(42).shuffle(ids)
    selected=[];seen=set()
    for i in ids:
        patient=ds.rows[i]["patient_id"]
        if patient not in seen:
            selected.append(i);seen.add(patient)
        if len(selected)==args.frames:break
    if len(selected)!=args.frames:p.error("Недостаточно разных пациентов")
    pairs=[ds[i] for i in selected]
    images=torch.stack([x for x,y in pairs]);targets=torch.stack([y for x,y in pairs])
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    base=saved["config"].get("base_channels",32)
    model=UNet(out_channels=5,base_channels=base)
    weights=saved["model_state_dict"]
    if weights['out.weight'].shape[0]!=1:p.error("Нужны исходные бинарные веса CAMUS")
    result=model.load_state_dict({k:v for k,v in weights.items() if not k.startswith("out.")},strict=False)
    assert set(result.missing_keys)=={"out.weight","out.bias"} and not result.unexpected_keys
    criterion=ForegroundSegmentationLoss(args.background_weight)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    run=ROOT/"outputs/training/overfit"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(out_channels=5,base_channels=base,seed=42,diagnostic_only=True,
                  selection_indices=selected,loss="0.5 weighted CE + 0.5 foreground soft Dice",
                  metric="hard per-class Dice aggregated over same 8 training images")
    (run/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (run/"selection.json").write_text(json.dumps([ds.rows[i] for i in selected],indent=2),encoding="utf-8")
    @torch.inference_mode()
    def evaluate():
        model.eval();inter=torch.zeros(4);den=torch.zeros(4);loss=0.;bg=0
        for x,y in zip(images,targets):
            logits=model(x[None]);loss+=criterion(logits,y[None]).item()
            pred=logits.argmax(1)[0];bg+=int((pred==0).sum())
            for k in range(1,5):
                inter[k-1]+=((pred==k)&(y==k)).sum();den[k-1]+=(pred==k).sum()+(y==k).sum()
        return loss/len(images),(2*inter/den.clamp_min(1)).tolist(),bg/targets.numel()
    print(f"Diagnostic: {len(images)} training frames, {args.steps} steps, {args.image_size}px, CPU threads={args.threads}",flush=True)
    print(f"Results: {run}",flush=True)
    started=time.perf_counter();best=-1
    with (run/"history.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["step","loss","mean_dice","dice1","dice2","dice3","dice4","predicted_background","seconds"])
        for step in range(args.steps+1):
            if step:
                model.train();batch=torch.randperm(len(images))[:2]
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(model(images[batch]),targets[batch])
                if not torch.isfinite(loss):raise RuntimeError("Нечисловая ошибка")
                loss.backward();optimizer.step()
            if step%20==0 or step==args.steps:
                loss,dice,bg=evaluate();mean=sum(dice)/4
                writer.writerow([step,loss,mean,*dice,bg,time.perf_counter()-started]);f.flush()
                print(f"Step {step}: loss={loss:.4f}, same-frame Dice={mean:.4f}, classes={[round(v,3) for v in dice]}, bg={bg:.1%}",flush=True)
                if step:
                    ck={"epoch":step,"step":step,"model_state_dict":model.state_dict(),"config":config,
                        "same_frame_dice":mean,"class_dice":dice,"diagnostic_only":True}
                    torch.save(ck,run/"last.pt")
                    if mean>best:best=mean;torch.save(ck,run/"best.pt")
    print("Finished diagnostic only; no validation score or generalization claim.",flush=True)


if __name__=="__main__":main()
