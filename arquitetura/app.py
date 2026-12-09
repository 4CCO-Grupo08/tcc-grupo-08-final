from flask import Flask, request
import io, base64, json, boto3, datetime
import uuid
from PIL import Image
from flask_cors import CORS, cross_origin
import os
from ultralytics import YOLO
import arcface_s3_ajustado

app = Flask(__name__)
CORS(app)

bucket_raw_name = os.environ['BUCKET_RAW']
bucket_trusted_name = os.environ['BUCKET_TRUSTED']
bucket_client_name = os.environ['BUCKET_CLIENT']

session = boto3.Session(
    aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY'],
    aws_session_token=os.environ['AWS_SESSION_TOKEN']
)
s3 = session.resource(u's3')

model_yolo = YOLO("yolo_sgd_best.pt")

model_arcface = arcface_s3_ajustado.obter_modelo()
refs_arcface = None

last_update_arcface = datetime.datetime.now()

@app.route("/")
@cross_origin(supports_credentials=True)
def hello_world():
    return "<p>Hello, World!</p>"

'''
Responsável por receber uma imagem, e realizar o reconhecimento facial na mesma, com base
nas referências presentes na pasta /missing_database/child.
'''
@app.post("/detect-yolo")
@cross_origin(supports_credentials=True)
def detect_yolo():
    global last_update_arcface, model_arcface, refs_arcface
    if datetime.datetime.now() - last_update_arcface > datetime.timedelta(seconds=300):
        try:
            refs_arcface = arcface_s3_ajustado.obter_referencias(model_arcface)
        except Exception as e:
            refs_arcface = None
        last_update_arcface = datetime.datetime.now()

    try:
        payload = request.get_json()
        image_base64 = payload["image"]
        img_b64dec = base64.b64decode(image_base64)

        img_byteIO = io.BytesIO(img_b64dec)

        imagem_original = Image.open(img_byteIO)

        results = model_yolo(imagem_original, device='cpu', save=False)

        categories = ['Adult', 'Child', 'Missing']

        final_boxes = []

        has_children = False

        for box in results[0].boxes:

            category = "Child" if int(box.cls.item()) == 1 else "Adult"

            if category == 'Child' or category == 'Missing':
                has_children = True

            xywh = box.xywh[0].numpy().copy()
            x = int(xywh[0] - xywh[2] / 2)
            y = int(xywh[1] - xywh[3] / 2)
            w = int(xywh[2])
            h = int(xywh[3])
            final_boxes.append({
                'x': x,
                'y': y,
                'w': w,
                'h': h,
                'category': category
            })

        timestamp = datetime.datetime.now().isoformat()
        id = timestamp + '-' + str(uuid.uuid4())
        key_start = 'detect_database/' + ('child/' if has_children else 'no_child/')
        key_imagem = key_start + 'images/' + id + '.{im_format}'.format(im_format=imagem_original.format)
        key_dados = key_start + 'deteccoes/' + id + '.json'

        if refs_arcface != None:
            results_arcface = arcface_s3_ajustado.verificar_deteccoes_yolo({"boxes": final_boxes, "Key": key_dados, "Key_imagem": key_imagem}, imagem_original, model_arcface, refs_arcface)
            
            for i in range(len(final_boxes)):
                if results_arcface[i]['arcface_status'] == 'MATCH':
                    final_boxes[i]['category'] = 'Missing'
        
        try:
            bucket_raw = s3.Bucket(bucket_raw_name)

            path_test = './tmp/output.jpg'
            
            imagem_original.save(path_test)

            bucket_raw.upload_file('./tmp/output.jpg', key_imagem)
            os.remove(path_test)

            bucket_trusted = s3.Bucket(bucket_trusted_name)

            json_dados = {
                "key": key_dados,
                "key_imagem": key_imagem,
                "boxes": final_boxes,
                "num_boxes": len(final_boxes),
                "timestamp": timestamp
            }
            bucket_trusted.put_object(Body=json.dumps(json_dados), Key=key_dados)


        except Exception as e:
            print(str(e))

        return {"status": "success", "boxes": final_boxes}

    except Exception as e:
        return {"status": "error", "detail": str(e)}


'''
Retorna todas as detecções realizadas pelo sistema até o momento, em formato resumido.
Retorna a key para ser utilizada no endpoint "/detection/<path:key>"
'''
@app.get("/detections")
@cross_origin(supports_credentials=True)
def detections():
    bucket_trusted = s3.Bucket(bucket_trusted_name)

    files = []

    for teste in bucket_trusted.objects.all():
        new_file = teste.get()['Body'].read().decode('utf-8')
        json_content = json.loads(new_file)
        files.append(json_content)

    return files

'''
Retorna detalhes de uma detecção específica, a partir de sua key nos buckets. Retorna a
imagem em que a detecção foi realizada e suas respectivas caixas de detecção.
'''
@app.get("/detection/<path:key>")
@cross_origin(supports_credentials=True)
def detections_by_key(key):
    bucket_trusted = s3.Bucket(bucket_trusted_name)
    objeto_detect = bucket_trusted.Object(key)

    file = objeto_detect.get()['Body'].read().decode('utf-8')
    json_content = json.loads(file)


    bucket_raw = s3.Bucket(bucket_raw_name)
    objeto_image = bucket_raw.Object(json_content['key_imagem'])

    image = objeto_image.get()['Body']

    im = Image.open(image)

    byte_stream = io.BytesIO()

    im.save(byte_stream, format=im.format)

    json_content['image'] = base64.b64encode(byte_stream.getvalue()).decode('ascii')

    return json_content

'''
Retorna dados resumidos de todo o histórico de detecção, para apresentação na dashboard
do front-end do sistema.
'''
@app.get("/dashboard-data")
@cross_origin(supports_credentials=True)
def dashboard_data():
    bucket_client = s3.Bucket(bucket_client_name)
    objeto_detect = bucket_client.Object('dados_dashboard.json')

    file = objeto_detect.get()['Body'].read().decode('utf-8')
    json_content = json.loads(file)

    return json_content

'''
Upload de múltiplas imagens para uso como referências pelo reconhecimento realizado com o
ArcFace.
'''
@app.post("/upload-images")
@cross_origin(supports_credentials=True)
def upload_images():
    try:
        payload = request.get_json()
        images_base64 = payload["images"]


        for image_base64 in images_base64:
            img_b64dec = base64.b64decode(image_base64)

            img_byteIO = io.BytesIO(img_b64dec)

            imagem_original = Image.open(img_byteIO)

            results = model_yolo(imagem_original, device='cpu', save=False)

            categories = ['Adult', 'Child']

            txt_content = ''

            has_children = False

            for box in results[0].boxes:
                category = "Child" if int(box.cls.item()) == 1 else "Adult"

                if category == 'Child':
                    has_children = True

                xywh = box.xywh[0].numpy().copy()
                x = int(xywh[0] - xywh[2] / 2)
                y = int(xywh[1] - xywh[3] / 2)
                w = int(xywh[2])
                h = int(xywh[3])

                txt_content += f'{int(box.cls.item())} {x} {y} {w} {h}\n'

            try:
                bucket_raw = s3.Bucket(bucket_raw_name)

                path_test = './tmp/output.jpg'
                timestamp = datetime.datetime.now().isoformat()
                id = timestamp + '-' + str(uuid.uuid4())

                key_start = 'missing_database/' + ('child/' if has_children else 'no_child/')

                key_imagem = key_start + 'images/' + id + '.{im_format}'.format(im_format=imagem_original.format)
                imagem_original.save(path_test)

                bucket_raw.upload_file('./tmp/output.jpg', key_imagem)
                os.remove(path_test)

                key_dados = key_start + 'labels/' + id + '.txt'
                bucket_raw.put_object(Body=txt_content.encode('utf-8'), Key=key_dados)

            except Exception as e:
                print(str(e))

        return {"status": "success"}

    except Exception as e:
        return {"status": "error", "detail": str(e)}
