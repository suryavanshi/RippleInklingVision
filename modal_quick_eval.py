"""One short-lived GPU job evaluating 100 images from the preserved Inkling adapter."""
import json
from pathlib import Path
import subprocess

import modal

ROOT=Path(__file__).resolve().parent
BASE='vllm/vllm-openai@sha256:58193a63802aaab39ed85badb914a8cff3ccc5220f0ae8c17e275a439bee630e'
image=(modal.Image.from_registry(BASE,
        setup_dockerfile_commands=['RUN ln -sf /usr/bin/python3 /usr/local/bin/python'])
    .pip_install('pydantic==2.14.3','fastapi[standard]>=0.133.0,<0.137.0',
        'starlette>=1.0.1,<1.1','aiohttp==3.14.5','typer==0.29.1',
        'rich==15.0.0','cloudpickle==3.1.2','importlib-metadata==10.1.0')
    .entrypoint([])
    .pip_install('transformers==4.57.1','accelerate==1.11.0','datasets==4.3.0',
        'pillow==12.0.0','safetensors==0.6.2','huggingface_hub==0.36.0','numpy==2.2.6')
    .env({'HF_HOME':'/work/hf','PYTHONPATH':'/opt/ripple','PYTHONUNBUFFERED':'1',
          'TOKENIZERS_PARALLELISM':'false','RIPPLE_MLP_CHUNK':'1024'})
    .add_local_dir(ROOT/'vision_tools','/opt/ripple/vision_tools',ignore=['__pycache__'])
    .add_local_dir(ROOT/'hf_model','/opt/ripple/hf_model',ignore=['__pycache__'])
    .add_local_dir(ROOT/'upstream','/opt/ripple/upstream',ignore=['__pycache__']))
work=modal.Volume.from_name('ripple-vision-workspace',version=2)
weights=modal.Volume.from_name('shared-model-weights',version=2)
app=modal.App('rippleinkling-step700-quick100')
RUN='rippleinkling-step700-quick100-v1'


@app.function(image=image,gpu=['B300','B200','H200'],cpu=8,memory=98304,
              timeout=1800,scaledown_window=2,volumes={'/work':work,'/models':weights})
def evaluate():
    command=['python','-m','vision_tools.evaluate_grounding',
        '--model','/models/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671',
        '--checkpoint','/work/runs/sft-inkling2-diverse-100k-1024-v1/checkpoint-700',
        '--checkpoint-only','--sample-count','100','--image-token-budget','1024',
        '--max-long-side','1280','--batch-size','4','--run',RUN]
    output=Path('/work/evaluations')/RUN
    output.mkdir(parents=True,exist_ok=True)
    try:
        with (output/'evaluation.log').open('w') as log:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=process.wait()
        if code:raise RuntimeError(f'Quick evaluation exited {code}')
        return json.loads((output/'report.json').read_text())
    finally:work.commit()


if __name__=='__main__':
    from vision_tools.auth import load_modal_credentials
    load_modal_credentials()
    with modal.enable_output(),app.run(detach=True):
        call=evaluate.spawn()
        record={'app_id':app.app_id,'call_id':call.object_id,'run':RUN,
                'training_step':700,'sample_count':100,'training_complete':False}
        (ROOT/'reports/quick100-call.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
