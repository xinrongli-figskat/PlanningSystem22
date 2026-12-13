from pathlib import Path
import hashlib,json,time, warnings,tempfile,re
import numpy as np
import SimpleITK as sitk
import pydicom,vtk
from planning.coords import Volume
from planning.features import prepare_anatomy,extract_features,export_region_labels
from planning.plan import Plan
from planning.params import load_params
from planning.calibration import fit_internal_calibration
from planning.image_io import read_mha,write_mha
from planning.anatomy.voxelize import mesh_to_mask,component_nearest_point
from planning.anatomy.body import same_image_geometry
warnings.filterwarnings('ignore',category=UserWarning,module='pydicom')
baseline=Path('result/p1_convergence_bxvt1fxg')
old=json.loads((baseline/'verification.json').read_text(encoding='utf-8'))
old_meta=json.loads((baseline/'regions/regions.json').read_text(encoding='utf-8'))
out=Path(tempfile.mkdtemp(prefix='p234_review_',dir='result')).resolve()
def log(*args): print(*args,flush=True)
log('output',out.name)
files=[f for f in Path('DICOMDB').rglob('*') if f.is_file()]
tags=['ImagePositionPatient','ImageOrientationPatient','PixelSpacing','SeriesInstanceUID','Modality','PatientAge','Rows','Columns','RescaleSlope','RescaleIntercept']
ds=[pydicom.dcmread(str(f),specific_tags=tags,stop_before_pixels=True) for f in files]
assert len(ds)==270 and len({d.SeriesInstanceUID for d in ds})==1
ori=np.array(ds[0].ImageOrientationPatient,float).reshape(2,3);normal=np.cross(*ori)
order=np.argsort([np.dot(d.ImagePositionPatient,normal) for d in ds])
rd=sitk.ImageSeriesReader();rd.SetFileNames([str(files[i]) for i in order]);ct=rd.Execute()
assert ct.GetSize()==(512,512,270)
# Independent HU check including first, central and last planes.
for k in [0,135,269]:
    dd=pydicom.dcmread(str(files[order[k]]));truth=dd.pixel_array*float(dd.RescaleSlope)+float(dd.RescaleIntercept)
    assert np.allclose(sitk.GetArrayViewFromImage(ct)[k],truth)
nii=sitk.ReadImage(str(next(Path('DICOMDB.nii').rglob('*.nii'))))
nii_equal=np.array_equal(sitk.GetArrayViewFromImage(ct),sitk.GetArrayViewFromImage(nii))
assert nii_equal and same_image_geometry(ct,nii)
log('dicom',ct.GetSize(),ct.GetSpacing(),'nii pixel equality',nii_equal,'geo',same_image_geometry(ct,nii))
del nii
rec=json.loads(next(Path('result').rglob('fea_preprocess_20260716_125643.json')).read_text(encoding='utf-8-sig'))
geo=rec['ct_image'];assert np.allclose(ct.GetOrigin(),geo['ct_origin'],atol=1e-5) and np.allclose(ct.GetSpacing(),geo['ct_spacing']) and list(ct.GetSize())==geo['ct_size']
g=rec['geometry']; e,t=map(np.array,(g['screw_entry_point'],g['screw_tip_point']));direction=(t-e)/np.linalg.norm(t-e)
original=np.array(g['screw_axis_vector']); deviation=np.degrees(np.arccos(np.clip(original@direction/np.linalg.norm(original),-1,1)))
bone=next(Path('result').rglob(Path(rec['geometry_files']['bone_stl_path']).name))
reader=vtk.vtkSTLReader();reader.SetFileName(str(bone));reader.Update()
part=component_nearest_point(reader.GetOutput(),e)
ed=vtk.vtkFeatureEdges();ed.SetInputData(part);ed.BoundaryEdgesOn();ed.NonManifoldEdgesOn();ed.ManifoldEdgesOff();ed.FeatureEdgesOff();ed.Update()
log('mesh',reader.GetOutput().GetNumberOfCells(),part.GetNumberOfCells(),part.GetBounds(),'open/nonmanifold edges',ed.GetOutput().GetNumberOfCells())
b=mesh_to_mask(part);bounds=np.array(part.GetBounds()).reshape(3,2)
corners=[ct.TransformPhysicalPointToContinuousIndex(tuple(pt)) for pt in __import__('itertools').product(*bounds.tolist())]
lo=np.maximum(0,np.floor(np.min(corners,axis=0)).astype(int)-16);hi=np.minimum(ct.GetSize(),np.ceil(np.max(corners,axis=0)).astype(int)+17)
crop=sitk.RegionOfInterest(ct,(hi-lo).tolist(),lo.tolist())
mask=sitk.Resample(b,crop,sitk.Transform(),sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
arr=sitk.GetArrayFromImage(mask).astype(bool); vals=sitk.GetArrayViewFromImage(crop)
log('crop',crop.GetSize(),'bone voxels',int(arr.sum()),'medianHUin',float(np.median(vals[arr])))
from planning.feature_pipeline import FEATURE_COLUMNS
from planning.pose_recovery import shaft_estimate
from planning.trajectory import Trajectory
from planning.anatomy.safety import screw_surface_points
from planning.anatomy.body import same_image_geometry
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

v=Volume.from_sitk(crop);p=load_params()
trace=[]
a=prepare_anatomy(v,mask,params=p,trace=trace.append)
(out/'search_trace.json').write_text(json.dumps(trace,allow_nan=False))
plan=Plan(e,t-e,float(np.linalg.norm(t-e)),old_meta['plan']['outer_diameter_mm'],None,side=old_meta['plan']['side'])
age_raw=str(ds[0].get('PatientAge',''))
age=float(age_raw[:3]) if re.fullmatch(r'\d{3}Y',age_raw) else None
pose_mesh=next(Path('result').rglob(Path(rec['geometry_files']['screw_stl_path']).name))
sr=vtk.vtkSTLReader();sr.SetFileName(str(pose_mesh));sr.Update()
fit=shaft_estimate(sr.GetOutput(),direction)
new=Plan(fit['entry'],fit['axis'],fit['length_mm'],plan.outer_diameter,None,side=plan.side)
result={}
def tidy(x):
 return {k:(None if isinstance(y,float) and not np.isfinite(y) else y) for k,y in x.items()}
def alarms(proposal,row):
 tr=Trajectory(proposal.entry,proposal.axis,proposal.length,proposal.outer_diameter)
 cfg=p['safety']
 surf,times=screw_surface_points(tr,cfg['axial_step'],cfg['n_ring'])
 ring,_=screw_surface_points(Trajectory(proposal.tip,proposal.axis,0.,proposal.outer_diameter),cfg['axial_step'],cfg['n_ring'])
 surf=np.vstack((surf,ring));times=np.r_[times,np.full(len(ring),proposal.length)]
 if row['geometry_status']=='indeterminate':return {}
 shaft=surf[times>row['t_in_mm']+cfg['entry_zone']]
 wall=a.phi_bone.query(shaft);canal=a.phi_canal.query(surf)
 assert np.isclose(-wall.max(),row['wall_min_clearance_mm']) and np.isclose(canal.min(),row['canal_min_distance_mm'])
 return {'wall':shaft[np.argmax(wall)].tolist(),'canal':surf[np.argmin(canal)].tolist()}
for name,pl in [('archived',plan),('mesh_estimate',new)]:
 row=extract_features(v,a,pl,p,age=age)
 meta=export_region_labels(v,a,pl,out/name,p)
 for key in ('bone_fingerprint','reference_ct_fingerprint'):
  assert meta[key]==old_meta[key]
 if name=='archived':assert meta['plan']==old_meta['plan']
 packed=sitk.GetArrayFromImage(read_mha(out/name/'regions.mha'))
 for i in range(1,7):
  im=read_mha(out/name/('f%d.mha'%i))
  assert same_image_geometry(crop,im)
  sel=sitk.GetArrayFromImage(im)>0
  assert np.array_equal(sel,(packed & (1<<(i-1)))>0)
  if i==4:
   if sel.any():assert np.isclose(row['f4_body_hu'],v.array[sel].mean())
   else:assert np.isnan(row['f4_body_hu'])
 row.pop('f10_age',None)
 result[name]={'features':tidy(row),'alert_locations':alarms(pl,row)}
assert old_meta['params_fingerprint']==meta['params_fingerprint']
for k in ('f1_entry_hu','f3_tip_hu','f5_thread_hu','f6_cv','f7_insert_len_mm'):
 assert np.isclose(old['features'][k],result['archived']['features'][k],rtol=0,atol=1e-8)
write_mha(crop,out/'ct.mha');write_mha(mask,out/'bone.mha')
result.update(pose=fit,junctions=a.body_region.junction_status,points=a.body_region.junction_points,
 sides={s.side_lps:{'iterations':s.iterations,'status':s.status,'reason':s.exit_reason,'last_angle':s.last_angle_change_deg,
                    'center':s.isthmus_center.tolist() if s.status=='ok' else None,
                    'width_mm':s.width_inscribed_outer if s.status=='ok' else None,
                    'axis':s.axis.tolist() if s.status=='ok' else None} for s in a.pedicles.sides.values()},
 pose_delta=dict(entry_mm=float(np.linalg.norm(new.entry-plan.entry)),tip_mm=float(np.linalg.norm(new.tip-plan.tip)),
 angle_deg=float(np.degrees(np.arccos(np.clip(new.axis@plan.axis,-1,1))))))
(out/'comparison.json').write_text(json.dumps(result,allow_nan=False,indent=2))
(out/'reference_template.json').write_text(json.dumps(dict(reference_ct_fingerprint=meta['reference_ct_fingerprint'],left=None,right=None,final_trabecular_mask=None),indent=2))
from planning.review_reference import compare
log('reference status',compare(out,out/'reference_template.json'))
def review_image(rec,ax):
 center=np.array(rec['center']);axis=np.array(rec['axis'])
 u=np.cross(axis,[0,0,1]);u/=np.linalg.norm(u);w=np.cross(u,axis)
 x=np.linspace(-22,22,121);uu,ww=np.meshgrid(x,x)
 points=center+uu[:,:,None]*u+ww[:,:,None]*w
 hu=v.sample_linear(points.reshape(-1,3)).reshape(uu.shape)
 bonev=Volume.from_sitk(mask).sample_nearest(points.reshape(-1,3)).reshape(uu.shape)
 ax.imshow(hu,origin='lower',extent=(-22,22,-22,22),cmap='gray',vmin=-150,vmax=950)
 if bonev.min()<0.5<bonev.max():ax.contour(uu,ww,bonev,levels=[0.5],colors=['cyan'],linewidths=0.5)
 if rec.get('contour'):
  delta=np.array(rec['contour'])-center
  ax.scatter(delta@u,delta@w,s=1,c='orange')
 ax.plot(0,0,'r+');ax.set_title('%s  iteration %d'%(rec['side'],rec['iteration']));ax.axis('off')
for side in ('left','right'):
 rows=[z for z in trace if z['side']==side]
 if not rows:continue
 sampled=[rows[i] for i in sorted(set([0,1 if len(rows)>1 else 0,len(rows)//2,len(rows)-1]))]
 fig,axes=plt.subplots(1,len(sampled),figsize=(4*len(sampled),4))
 for z,ax in zip(sampled,np.atleast_1d(axes)):review_image(z,ax)
 fig.tight_layout();fig.savefig(out/(side+'_search.png'));plt.close(fig)
# Show CT slices through the actual extremal sample for each pose.
fig,axes=plt.subplots(2,2,figsize=(9,9))
for col,(name,pl) in enumerate([('archived',plan),('mesh_estimate',new)]):
 for rr,key in enumerate(('wall','canal')):
  ax=axes[rr,col]
  point=result[name]['alert_locations'].get(key)
  if point is None:ax.axis('off');continue
  idx=v.geom.world_to_cindex([point])[0];k=int(round(idx[2]))
  ax.imshow(v.array[k],origin='lower',cmap='gray',vmin=-150,vmax=950)
  ax.contour(arr[k],levels=[.5],colors=['cyan'],linewidths=.6)
  ax.plot(idx[0],idx[1],'r+');ax.set_title(name+' / '+key);ax.axis('off')
fig.tight_layout();fig.savefig(out/'alert_points.png');plt.close(fig)
log('RESULT',result['sides'],result['junctions'],result['pose_delta'],fit['residual_rms_mm'])
for name in ('archived','mesh_estimate'):
 z=result[name]['features'];log(name,{k:z.get(k) for k in FEATURE_COLUMNS[:-1]},z['geometry_status'])
