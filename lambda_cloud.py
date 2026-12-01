"""Small Lambda API client; credentials stay outside the project and logs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
API = 'https://cloud.lambda.com/api/v1/'


def public_status(value):
    if isinstance(value,dict):
        return {key:('[redacted]' if any(word in key.lower() for word in ['token','secret','password'])
                     else public_status(item)) for key,item in value.items()}
    if isinstance(value,list):return [public_status(item) for item in value]
    return value


def credentials(path):
    result = {}
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.removeprefix('export ').split('=', 1)
            result[key.strip()] = value.strip().strip('\"\'')
    return result


def request(endpoint, payload=None, env_file=None):
    token = os.environ.get('LAMBDA_API_KEY')
    if not token:
        token = credentials(env_file or ROOT.parent.parent / '.env')['LAMBDA_API_KEY']
    req = urllib.request.Request(API + endpoint,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/json',
                 'Content-Type': 'application/json', 'User-Agent': 'ripplevision-lambda/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'Lambda HTTP {error.code}: {error.read().decode()[:1000]}') from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inventory', 'launch', 'status', 'terminate'])
    parser.add_argument('--env-file')
    parser.add_argument('--instance-type', default='gpu_4x_h100_sxm5')
    parser.add_argument('--region', default='us-south-3')
    parser.add_argument('--ssh-key', default='mojo')
    parser.add_argument('--instance-id')
    parser.add_argument('--max-hourly-usd', type=float, default=20.)
    parser.add_argument('--name',default='ripple-inkling-h100-train')
    parser.add_argument('--record',default='lambda-instance.json')
    args = parser.parse_args()
    def api(endpoint, payload=None): return request(endpoint, payload, args.env_file)
    record_path = ROOT / 'reports' / args.record
    if record_path.parent != ROOT/'reports':raise ValueError('Record must be a report filename')
    if args.action == 'inventory':
        types = api('instance-types')['data']
        print(json.dumps({'instances': public_status(api('instances')['data']), 'types': {
            key: value for key, value in types.items()
            if any(name in key for name in ['h100', 'h200', 'b200'])}}, indent=2))
        return
    if args.action == 'launch':
        existing = [item for item in api('instances')['data']
                    if item.get('name', '').startswith('ripple-inkling-')
                    and item['status'] not in ['terminated', 'terminating']]
        if existing:
            raise RuntimeError('An Inkling Lambda instance already exists; inspect it instead of duplicating it')
        kind = api('instance-types')['data'][args.instance_type]
        hourly = kind['instance_type']['price_cents_per_hour'] / 100
        if hourly > args.max_hourly_usd:
            raise RuntimeError(f'Instance ${hourly}/hour exceeds configured cap')
        payload = {'region_name': args.region, 'instance_type_name': args.instance_type,
                   'ssh_key_names': [args.ssh_key], 'name': args.name}
        record = {'status': 'launch_requested', 'request': payload, 'hourly_usd': hourly,
                  'requested_at': datetime.now(timezone.utc).isoformat()}
        record_path.write_text(json.dumps(record, indent=2) + '\n')
        # Never retry an ambiguous launch: first inspect /instances to avoid double billing.
        try:
            launched = api('instance-operations/launch', payload)['data']
        except Exception as error:
            record.update(status='launch_failed_or_unknown', error=str(error))
            record_path.write_text(json.dumps(record, indent=2) + '\n')
            raise
        record.update(status='booting', **launched)
        record_path.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record, indent=2))
        return
    identifier = args.instance_id
    if not identifier:
        identifier = json.loads(record_path.read_text())['instance_ids'][0]
    if args.action == 'status':
        print(json.dumps(public_status(api('instances/' + identifier)), indent=2))
    else:
        print(json.dumps(public_status(api('instance-operations/terminate', {'instance_ids': [identifier]})), indent=2))


if __name__ == '__main__':
    main()
