"""Reduce a verified, read-only V2 derivative tree to a new local directory. Never publish automatically."""
import csv,hashlib,json,os,re,sys,tempfile
from pathlib import Path
import numpy as np
import analysis as a
HERE=Path(__file__).resolve().parent
A='subject task run '; K=A+'beta_volume_index '; B='accuracy response_time load validity polarity '
layout={
 'metadata_schaefer100_qc.csv':K+B+'trial_index onset_conclusion stim_file trial_type_corrected motion_qc_status motion_fail_run roi_outlier usable_main n_control_trials',
 'roi_labels_schaefer100.csv':'atlas_value roi_label column',
 a.raw:K+'trial_index '+' '.join(f'roi_{n:03}' for n in range(1,101)),
 'lss_design_diagnostics.csv':K+'target_vif',
 'fmriprep_qc_summary.csv':A+'mean_fd prop_fd_gt_05 qc_status',
 'all_events_clean.csv':A+B+'trial_index onset_original duration_original trial_type_original trial_type_corrected is_reasoning stim_file text_key text_length',
 'loso_fold_results.csv':'condition target_task reference family k heldout_subject r2',
 'factor_scores_main_exclude_roi_outliers.csv':K+B+'model_type n_factors factor_01 factor_02 factor_03',
 'factor_model_selection_main_exclude_roi_outliers.csv':'model_type n_factors n_trials_used mean_test_reconstruction_r2 mean_test_log_likelihood',
 'split_half_factor_stability_main_exclude_roi_outliers_perm1000.csv':'n_factors mean_factor_congruence',
 'bootstrap_factor_stability_main_exclude_roi_outliers_perm1000.csv':'n_factors mean_factor_congruence',
 'behavior_rt_models_main_exclude_roi_outliers.csv':'model_name formula term estimate p_value'
}
for key in ('load','polarity','validity'):
    for field in ('subject','task','condition'):
        layout[f'tensor_{key}_tucker_secondary_convergent_final_{field}_labels.csv']=field

def csv_copy(source,out,mapping):
    columns=layout[source.name].split(); text=('premise1','premise2','premise3','conclusion')
    with source.open(encoding='utf-8-sig',newline='') as fi,out.open('x',encoding='utf-8',newline='') as fo:
        w=csv.DictWriter(fo,columns,lineterminator='\n');w.writeheader()
        for row in csv.DictReader(fi):
            if source.name.startswith('factor_scores_') and not (row['model_type']=='factor_analysis' and int(row['n_factors'])==3):continue
            if source.name=='all_events_clean.csv':
                if row['is_reasoning'].lower()!='true':continue
                parts=[row[k] for k in text];assert all(parts)
                row['text_length']=sum(map(len,parts))
                row['text_key']=hashlib.sha256(json.dumps(parts,ensure_ascii=False).encode()).hexdigest()
            values={k:row[k] for k in columns}
            for k in ('subject','heldout_subject'):
                if k in values: values[k]=mapping[values[k]]
            if 'term' in values:
                for who,pseudo in mapping.items(): values['term']=values['term'].replace('[T.'+who+']','[T.'+pseudo+']')
            w.writerow(values)

def build(source,target):
    if not __debug__:raise RuntimeError('Disable Python optimization')
    source,target=Path(source).resolve(),Path(target).absolute()
    if target.exists() or target.is_symlink():raise FileExistsError('Destination must be new')
    if target.resolve().is_relative_to(source):raise ValueError('Choose a destination outside the source tree')
    meta=json.loads((HERE/'v2.lock.json').read_text())
    for name,h in meta['files'].items():
        if a.sha(source/name)!=h:raise ValueError('Source mismatch: '+name)
    d=a.load(source); assert not d.reduced
    codes={s:f'P{i:03}' for i,s in enumerate(np.unique(d.people),1)}; assert len(codes)==17
    means,coverage,errors,digest=a.extract_regions(d)
    if digest!=meta['combined_nii']:raise ValueError('Image digest mismatch')
    # Temp directory and final tree have restricted directory mode; no crosswalk is saved.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out=Path(tmp)/'data-copy';out.mkdir(mode=0o700)
        for name in meta['files']:
            p=source/name;to=out/name;to.parent.mkdir(parents=True,exist_ok=True)
            if p.name.endswith('.nii.gz') or p.name.endswith('.provenance.json'):continue
            if p.suffix=='.csv':csv_copy(p,to,codes)
            elif p.suffix=='.npy':
                x=np.load(p,allow_pickle=False);assert x.dtype.kind in 'fi' and np.isfinite(x).all()
                np.save(to,x,allow_pickle=False)
            else: raise ValueError('Unexpected input type')
        raw=out/(d.p/a.raw).relative_to(source)
        raw.with_suffix('.provenance.json').write_text(json.dumps({'raw_csv_sha256':a.sha(raw),'scope':'Reduced processed inputs, not raw fMRI.'},sort_keys=True)+'\n',encoding='utf-8',newline='\n')
        np.savez(out/'regions.npz',errors=np.asarray(errors),source_digest=np.frombuffer(bytes.fromhex(digest),dtype=np.uint8),
                 **{f'means{r}':v for r,v in means.items()},**{f'coverage{r}':np.asarray(v) for r,v in coverage.items()})
        for p in out.rglob('*'):
            if p.is_file():
                p.chmod(0o600)
                if p.suffix in ('.csv','.json'):
                    text=p.read_text(encoding='utf-8')
                    if any(w in text for w in codes) or re.search(r'(?i)sub-[a-z0-9]+|/Users/|/home/|[a-z]:[\\/]',text):raise ValueError('Potential identifier or path in '+p.name)
        check=a.load(out);assert check.reduced
        for k in ('x','rt','ans','run','task','vif','labels','main','fail','out'):
            np.testing.assert_array_equal(getattr(d,k),getattr(check,k))
        for name,mask in d.masks.items():np.testing.assert_array_equal(mask,check.masks[name])
        assert list(check.people)==[codes[w] for w in d.people]
        out.rename(target)
    print(f'Checked {len(meta["files"])} files and {len(errors)} image series ({d.x.size} parcel means, max error {max(errors):.10g}).')
    print('Local pseudonymized copy only. Order and values remain linkable to the public study.')
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('python make_inputs.py ORIGINAL_V2 NEW_LOCAL_DIRECTORY')
    build(*sys.argv[1:])
