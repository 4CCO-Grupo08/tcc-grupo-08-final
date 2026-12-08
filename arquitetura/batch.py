import numpy as np
import io, base64, json, boto3, datetime
import uuid
import os


bucket_raw_name = os.environ['BUCKET_RAW']
bucket_trusted_name = os.environ['BUCKET_TRUSTED']
bucket_client_name = os.environ['BUCKET_CLIENT']

session = boto3.Session(
    aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY'],
    aws_session_token=os.environ['AWS_SESSION_TOKEN']
)
s3 = session.resource(u's3')

'''
Carregando todas os objetos de detecções realizadas, para montar um resumo de contagem de
cada tipo de detecção, tanto por data quanto geral, realizadas pelo sistema até o momento
'''

bucket_trusted = s3.Bucket(bucket_trusted_name)

dados_por_data = {}
total = {'Child': 0, 'Adult': 0, 'Other': 0, 'Missing': 0}

for objeto in bucket_trusted.objects.all():
    if 'detect_database/child/deteccoes/' in objeto.key:
        new_file = objeto.get()['Body'].read().decode('utf-8')
        dados = json.loads(new_file)
        date = dados['timestamp'].split('T')[0]

        if date not in dados_por_data:
            dados_por_data[date] = {'Child': 0, 'Adult': 0, 'Other': 0, 'Missing': 0}

        for box in dados['boxes']:
            categoria = box['category']
            dados_por_data[date][categoria] += 1
            total[categoria] += 1
        


bucket_client = s3.Bucket(bucket_client_name)

key_dados = 'dados_dashboard.json'

retorno = {
    'total': total,
    'by_date': dados_por_data
}

bucket_client.put_object(Body=json.dumps(retorno), Key=key_dados)