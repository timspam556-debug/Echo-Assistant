"""Extend an immutable temporal cache without reselecting or revising target masks."""
import argparse
from collections import defaultdict
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/training')]
from echo_ai.cardiac_source import Source
from echo_ai.temporal_context import causal_indices
from temporal_data import TemporalDataset,validate_splits,file_sha,resize_image


def child(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root):raise ValueError('Path outside dataset')
    return path


def extend(data,output,max_context=17,source=None,threads=2):
    data,output=Path(data).resolve(),Path(output).resolve()
    if data==output or data in output.parents or output in data.parents:raise ValueError('Use a separate output folder')
    if max_context<1 or threads<1:raise ValueError('Invalid settings')
    torch.set_num_threads(threads)
    report=json.loads((data/'report.json').read_text(encoding='utf-8'))
    if max_context<int(report['max_context']):raise ValueError('Cannot reduce cache coverage')
    train=TemporalDataset(data,'training',1);val=TemporalDataset(data,'validation',1)
    try:
        validate_splits(train,val)
        rows=train.rows+val.rows;metadata=train.sequences
        grouped=defaultdict(list)
        for row in rows:grouped[row['sequence_key']].append(row)
        if set(grouped)!=set(metadata):raise ValueError('Unexpected unused source sequences')
        original_meta=(data/'sequences.json').read_bytes()
        manifest_hashes={name:file_sha(data/name) for name in ['training.csv','validation.csv']}
        source_path=Path(source or report['source']).resolve();originals=None
        output.mkdir(parents=True,exist_ok=False)
        updated=dict(report,complete=False,max_context=max_context,source=str(source_path),extended_from=str(data),
                     original_sequences_sha256=hashlib.sha256(original_meta).hexdigest(),preserved_manifest_sha256=manifest_hashes,
                     processed_sequences=0,added_context_frames=0,counts=dict(training=len(train),validation=len(val)))
        report_path=output/'report.json'
        def write_report():report_path.write_text(json.dumps(updated,indent=2),encoding='utf-8')
        write_report()
        for name in manifest_hashes:shutil.copy2(data/name,output/name)
        for relative in sorted({row['sample_path'] for row in rows}):
            destination=child(output,relative);destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(child(data,relative),destination)
        for number,(key,seq) in enumerate(sorted(metadata.items()),1):
            old_indices=seq['frame_indices'];required=set(old_indices)
            for row in grouped[key]:required.update(causal_indices(int(row['frame_index']),max_context))
            indices=sorted(required);missing=sorted(required-set(old_indices));array=None;volume=None
            if missing:
                if originals is None:originals=Source(source_path)
                name=seq['source_image'];names=set(originals.names)
                if name not in names:name=name.removeprefix('cardiacUDC_dataset/')
                if name not in names:raise ValueError('Missing source volume: '+seq['source_image'])
                volume=originals.load(name);array=np.asarray(volume.dataobj)
                if array.ndim!=3 or not np.isfinite(array).all():raise ValueError('Invalid source volume')
                digest=hashlib.sha256(str(array.shape).encode()+np.ascontiguousarray(array).tobytes()).hexdigest()
                if digest!=seq['volume_sha256']:raise ValueError('Changed original source volume')
                if indices[-1]>=array.shape[2]:raise ValueError('Context outside source volume')
            destination=child(output,seq['frames_path']);destination.parent.mkdir(parents=True,exist_ok=True)
            if not missing:shutil.copy2(child(data,seq['frames_path']),destination)
            else:
                old=np.load(child(data,seq['frames_path']),mmap_mode='r',allow_pickle=False)
                size=int(report['image_size'])
                if old.shape!=(len(old_indices),size,size) or old.dtype!=np.float32:
                    old._mmap.close();raise ValueError('Invalid original context cache')
                cache=np.lib.format.open_memmap(destination,mode='w+',dtype='float32',shape=(len(indices),size,size))
                positions={frame:i for i,frame in enumerate(old_indices)}
                try:
                    for offset,frame in enumerate(indices):
                        cache[offset]=old[positions[frame]] if frame in positions else resize_image(array[:,:,frame].T,size)
                    cache.flush()
                finally:del cache;old._mmap.close()
            seq.update(frame_indices=indices,frames_sha256=file_sha(destination))
            updated['added_context_frames']+=len(missing);updated['processed_sequences']=number
            if number%10==0 or number==len(metadata):
                write_report();print(f'Extended sequences: {number}/{len(metadata)}',flush=True)
            del array,volume
        for name,digest in manifest_hashes.items():
            if file_sha(data/name)!=digest or file_sha(output/name)!=digest:raise ValueError('Target manifest changed')
        if (data/'sequences.json').read_bytes()!=original_meta:raise ValueError('Input metadata changed')
        (output/'sequences.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        for row in rows:
            if file_sha(child(output,row['sample_path']))!=row['file_sha256']:raise ValueError('Copied target changed')
        # Original splits and sample bytes are retained; the final caller can run the normal loader checks.
        updated.update(complete=True,context_frames=sum(len(seq['frame_indices']) for seq in metadata.values()))
        write_report()
        print(json.dumps({k:updated[k] for k in ['counts','max_context','context_frames','added_context_frames','complete']}),flush=True)
        return updated
    finally:train.close();val.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path);parser.add_argument('--max-context',type=int,default=17)
    parser.add_argument('--threads',type=int,default=2);args=parser.parse_args()
    extend(args.data,args.output,args.max_context,args.source,args.threads)
