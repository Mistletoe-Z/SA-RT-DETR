#!/usr/bin/env python3
"""Diagnose all raw decoder queries for each GT on forced SA experts."""
import argparse, csv, json, os, sys
from collections import defaultdict
from pathlib import Path
import torch
from torchvision.ops import box_iou
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.core import YAMLConfig
from src.solver._solver import BaseSolver
ROUTES=('x','l','m'); PREFIX={'x':'bin1/','l':'bin2/','m':'bin3/'}
NAMES={0:'A16_FA-18',1:'A14_KC-135',2:'A2_C-130',3:'A13_F-15',4:'A1_SU-35',5:'A17_TU-95',6:'A5_F-16',7:'A19_SU-34',8:'A3_C-17',9:'A9_P-3C',10:'A20_SU-24',11:'A8_B-52',12:'A10_B-1B',13:'A12_TU-22',14:'A7_E-3',15:'Aircraft carrier',16:'Cargo',17:'Destroyer',18:'Fishing Vessel',19:'Frigate',20:'Landing',21:'Motorboat',22:'Sailboat',23:'Submarine',24:'Yacht',25:'CV',26:'LMV',27:'SMV',28:'AFV',29:'MCV',30:'FSC'}
def arguments():
 p=argparse.ArgumentParser(); p.add_argument('-c','--config',required=True); p.add_argument('-r','--checkpoint',required=True); p.add_argument('--annotations',required=True); p.add_argument('--routes',nargs='+',choices=ROUTES,default=['x','m']); p.add_argument('--score-threshold',type=float,default=.6); p.add_argument('--device',default='cuda:0'); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--workers',type=int,default=4); p.add_argument('--output-dir',required=True); p.add_argument('--prefix',default='raw_query_diagnosis'); return p.parse_args()
def threshold(label): return .35 if 25<=int(label)<=30 else .5
def ratio(n,d): return n/d if d else 0.
def cxcywh_to_xyxy(boxes):
 cx,cy,w,h=boxes.unbind(-1); return torch.stack((cx-w/2,cy-h/2,cx+w/2,cy+h/2),-1)
def final_matches(result, gt_boxes, gt_labels, score_threshold):
 keep=result['scores']>=score_threshold; boxes=result['boxes'][keep]; labels=result['labels'][keep]; scores=result['scores'][keep]; used=set(); matched=set()
 for pi in scores.argsort(descending=True).tolist():
  label=int(labels[pi]); candidates=[gi for gi,y in enumerate(gt_labels.tolist()) if gi not in used and y==label]
  if not candidates: continue
  ix=torch.tensor(candidates,device=gt_boxes.device); ious=box_iou(boxes[pi].reshape(1,4),gt_boxes.index_select(0,ix))[0]; value,offset=ious.max(0)
  if float(value)>=threshold(label): gi=candidates[int(offset)]; used.add(gi); matched.add(gi)
 return matched
def main():
 a=arguments(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); coco=json.loads(Path(a.annotations).read_text()); image_route={int(im['id']):next((r for r,p in PREFIX.items() if im['file_name'].startswith(p)),None) for im in coco['images']}; cfg=YAMLConfig(a.config,val_dataloader={'total_batch_size':a.batch_size,'num_workers':a.workers}); device=torch.device(a.device); model=cfg.model.to(device).eval(); post=cfg.postprocessor.to(device).eval(); state=torch.load(a.checkpoint,map_location='cpu'); source=state['ema']['module'] if 'ema' in state else state['model']; matched,infos=BaseSolver._matched_state(model.state_dict(),source); model.load_state_dict(matched,strict=False); print('checkpoint_match',infos,flush=True)
 counts={r:defaultdict(lambda:defaultdict(float)) for r in a.routes}; images_seen=defaultdict(int); geometry=[]
 with torch.no_grad():
  for bi,(images,targets) in enumerate(cfg.val_dataloader):
   images=images.to(device); targets=[{k:v.to(device) for k,v in t.items()} for t in targets]; features=model.backbone(images)
   for route in a.routes:
    indices=[i for i,t in enumerate(targets) if image_route.get(int(t['image_id']))==route]
    if not indices: continue
    ix=torch.tensor(indices,device=device); subset_features=[f.index_select(0,ix) for f in features]; subset_targets=[targets[i] for i in indices]; outputs=model.experts[route](subset_features,None); raw_scores=outputs['pred_logits'].sigmoid(); raw_boxes=cxcywh_to_xyxy(outputs['pred_boxes']); results=post(outputs,torch.stack([t['orig_size'] for t in subset_targets]))
    for local,target in enumerate(subset_targets):
     scale=target['boxes'].new_tensor([images.shape[-1],images.shape[-2],images.shape[-1],images.shape[-2]]); gt_boxes=target['boxes']/scale; labels=target['labels']; matrix=box_iou(gt_boxes,raw_boxes[local]); final_gt=target['boxes']*target['boxes'].new_tensor([float(target['orig_size'][0])/images.shape[-1],float(target['orig_size'][1])/images.shape[-2],float(target['orig_size'][0])/images.shape[-1],float(target['orig_size'][1])/images.shape[-2]]); final_tp=final_matches(results[local],final_gt,labels,a.score_threshold); flattened=raw_scores[local].flatten()
     for gi,label_tensor in enumerate(labels):
      label=int(label_tensor); row=counts[route][label]; row['gt']+=1; max_iou=float(matrix[gi].max()); key=f"{int(target['image_id'])}:{gi}"
      if max_iou<.1: row['A1']+=1; category='A1'
      elif max_iou<threshold(label): row['A2']+=1; category='A2'
      else:
       qualified=matrix[gi]>=threshold(label); candidate=raw_scores[local][qualified]; s_correct=float(candidate[:,label].max()); s_any=float(candidate.max()); wrong=candidate.clone(); wrong[:,label]=-1.; s_wrong=float(wrong.max()); rank=1+int((flattened>s_correct).sum()); row['geometry']+=1; row['correct_score_sum']+=s_correct; row['wrong_score_sum']+=s_wrong; row['margin_sum']+=s_correct-s_wrong; row['rank_sum']+=rank; row['top300']+=int(rank<=300); geometry.append({'route':route,'image_id':int(target['image_id']),'gt_index':gi,'class_id':label,'key':key})
       if s_any<a.score_threshold: row['B']+=1; category='B'
       elif s_correct<a.score_threshold: row['C']+=1; category='C'
       else: row['D']+=1; row['E']+=int(gi not in final_tp); category='D'
      row['final_tp']+=int(gi in final_tp)
     images_seen[route]+=1
   if bi%20==0: print('progress',bi,dict(images_seen),flush=True)
 rows=[]
 for route in a.routes:
  for cid in range(31):
   x=counts[route][cid]; n=int(x['gt']); g=int(x['geometry']); d=int(x['D']); rows.append({'route':route,'class_id':cid,'class_name':NAMES[cid],'gt_instances':n,'A1_unseen_iou_lt_01':int(x['A1']),'A2_box_close_but_below_iou':int(x['A2']),'B_qualified_box_all_scores_low':int(x['B']),'C_high_wrong_but_correct_score_low':int(x['C']),'D_raw_correct_score_high':d,'E_raw_correct_but_not_final_tp':int(x['E']),'final_tp':int(x['final_tp']),'geometry_qualified_gt':g,'mean_correct_score_on_geometry':ratio(x['correct_score_sum'],g),'mean_strongest_wrong_score_on_geometry':ratio(x['wrong_score_sum'],g),'mean_margin_on_geometry':ratio(x['margin_sum'],g),'mean_correct_query_class_rank':ratio(x['rank_sum'],g),'top300_retention_rate':ratio(x['top300'],g),'A1_pct':ratio(x['A1'],n),'A2_pct':ratio(x['A2'],n),'B_pct':ratio(x['B'],n),'C_pct':ratio(x['C'],n),'D_pct':ratio(d,n),'E_given_D_pct':ratio(x['E'],d)})
 csvpath=out/f'{a.prefix}_x_m_per_class.csv'; fields=list(rows[0]);
 with csvpath.open('w',newline='',encoding='utf-8-sig') as f: writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
 payload={'checkpoint':str(Path(a.checkpoint).resolve()),'score_threshold':a.score_threshold,'images':dict(images_seen),'definitions':{'A1':'max query IoU < 0.1','A2':'0.1 <= max query IoU < class threshold','B':'qualified query exists but max score over all qualified query-class pairs < threshold','C':'some class is high but correct-class max over qualified queries < threshold','D':'correct-class max over qualified queries >= threshold','E':'D but GT is not a final class-aware postprocessor TP'},'fixed_geometry':geometry,'rows':rows}; (out/f'{a.prefix}_x_m_per_class.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
 lines=['# X/M all-query raw decoder diagnosis','',f'- checkpoint: `{a.checkpoint}`',f'- score threshold: {a.score_threshold:.2f}','- Uses every qualified raw query Q_g; no single-query assignment is used.','- E is a subset of D. Rank is among all 300×31 raw query-class scores.','']
 for route in a.routes:
  lines += [f'## {route.upper()} expert','', '| Class | GT | A1 | A2 | B | C | D | E/D | Rank | Top300 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
  for r in [v for v in rows if v['route']==route]: lines.append(f"| {r['class_id']:02d} {r['class_name']} | {r['gt_instances']} | {r['A1_pct']:.1%} | {r['A2_pct']:.1%} | {r['B_pct']:.1%} | {r['C_pct']:.1%} | {r['D_pct']:.1%} | {r['E_given_D_pct']:.1%} | {r['mean_correct_query_class_rank']:.1f} | {r['top300_retention_rate']:.1%} |")
  lines.append('')
 (out/f'{a.prefix}_x_m_per_class.md').write_text('\n'.join(lines)+'\n'); print('saved',csvpath,flush=True)
if __name__=='__main__': main()
