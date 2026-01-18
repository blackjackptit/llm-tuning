import boto3
import json

runtime = boto3.client('sagemaker-runtime', region_name='eu-central-1')
endpoint_name = 'hotel-llm-endpoint-20260118-011034'

queries = [
    #'Do you have any rooms available for tonight?',
    'What time is breakfast?',
    #'I need a taxi to the airport at 6 AM',
]

for query in queries:
    payload = {
        'inputs': f'### Instruction:\nYou are a hotel receptionist. Help the guest with their request.\n\n### Input:\n{query}\n\n### Response:\n',
        'parameters': {
            'max_new_tokens': 500,
            'temperature': 0.9,
            'do_sample': True,
        }
    }

    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Body=json.dumps(payload),
    )

    result = json.loads(response['Body'].read().decode())
    generated = result[0]['generated_text'].split('### Response:\n')[-1].split('###')[0].strip()
    
    print(f'Q: {query}')
    print(f'A: {generated}')
    print()