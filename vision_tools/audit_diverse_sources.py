"""Check the small FineVision sources before committing their sampling quotas."""
from collections import Counter
import json
from pathlib import Path

from huggingface_hub import HfApi,hf_hub_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .diverse_recipe import FINEVISION,MAX_ANSWER_TOKENS,MAX_QUESTION_TOKENS,RATING_KEYS,RECIPE,REVISIONS,split_files
from .prepare_diverse import candidate_rows, protected_hashes, raw_pairs


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    args=parser.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    info=HfApi().dataset_info(FINEVISION,revision=REVISIONS[FINEVISION])
    protected,previous_train=protected_hashes()
    results=[]
    for _,config,_,quota in [row for row in RECIPE if row[1] in ['vsr','ai2d_merged','chartqa']]:
        rows=turns=bounded=eligible_rows=0;rejected=Counter()
        for filename in split_files(info,config):
            path=hf_hub_download(FINEVISION,filename,repo_type='dataset',revision=REVISIONS[FINEVISION])
            with pq.ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(batch_size=256,columns=['texts',*RATING_KEYS],use_threads=False):
                    for row in batch.to_pylist():
                        eligible=sum(bool(q.strip() and a) and len(tokenizer.encode(q,add_special_tokens=False))<=MAX_QUESTION_TOKENS
                            and len(tokenizer.encode(a,add_special_tokens=False))<=MAX_ANSWER_TOKENS
                            for q,a,_ in raw_pairs(row,FINEVISION,rejected))
                        rows+=1;turns+=eligible;bounded+=min(3,eligible);eligible_rows+=bool(eligible)
        result={'source':config,'target_train_qas':quota,'rows':rows,'rows_with_eligible_turns':eligible_rows,
            'eligible_turns':turns,'eligible_qas_upper_bound_with_three_per_row':bounded,
            'note':'Upper bound before image grouping, duplicate-question removal, protected-image exclusion, and validation reservation.'}
        assignments={};seen=set();per_image=Counter();nt=nv=0
        for pairs,_,digest,_,_,_,_ in candidate_rows(FINEVISION,config,info,tokenizer,rejected):
            if digest in protected:continue
            if digest not in assignments:
                assignments[digest]='validation' if nv<60 and digest not in previous_train else 'train'
            for question,_,_,_,_ in pairs:
                if (digest,question) in seen:continue
                if assignments[digest]=='validation':
                    if nv>=60 or per_image[digest]:continue
                    nv+=1
                else:
                    if per_image[digest]>=3:continue
                    nt+=1
                seen.add((digest,question));per_image[digest]+=1
        result.update(isolated_exact_train_qas_after_dedup=nt,validation_qas=nv,
            viable_for_target=nt>=quota and nv==60,
            exact_count_note='Source in isolation; the final merged mixture also excludes cross-source duplicate image/questions.')
        results.append(result);print(json.dumps(result),flush=True)
    Path('/work/diverse100k-small-source-audit.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
