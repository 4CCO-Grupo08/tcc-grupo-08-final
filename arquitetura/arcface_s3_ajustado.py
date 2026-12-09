import os
import io
import csv
import json
import logging
from datetime import datetime, timezone

import boto3
import cv2
import numpy as np
from insightface.app import FaceAnalysis


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

BUCKET_RAW = os.environ["BUCKET_RAW"]
BUCKET_TRUSTED = os.environ["BUCKET_TRUSTED"]

PASTA_REFERENCIA = os.getenv(
    "REFERENCE_S3_PREFIX",
    "missing_database/child/images/"
)
PASTA_LABEL_REFERENCIA = os.getenv(
    "REFERENCE_LABEL_S3_PREFIX",
    "missing_database/child/labels/"
)
PASTA_DETECCOES = os.getenv(
    "DETECTIONS_S3_PREFIX",
    "detect_database/child/deteccoes/"
)
PASTA_IMAGENS_MATCH = os.getenv(
    "MATCH_IMAGES_S3_PREFIX",
    "detect_database/child/annotated_arcface/"
)
PASTA_RESULTADOS = os.getenv(
    "ARCFACE_RESULTS_S3_PREFIX",
    "detect_database/child/arcface_results/"
)
ARQUIVO_LOG_MATCH = os.getenv(
    "ARCFACE_LOG_S3_KEY",
    "detect_database/child/arcface_matches/log_matches.csv"
)

MODELO = os.getenv("ARCFACE_MODEL", "buffalo_l")
LIMIAR = float(os.getenv("ARCFACE_THRESHOLD", "0.50"))
CONFIANCA_DETECCAO = float(
    os.getenv("ARCFACE_CONFIDENCE", "0.50")
)
TAMANHO_DETECCAO = int(os.getenv("ARCFACE_DET_SIZE", "640"))

EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger("arcface-s3")

# Boto3 usa IAM Role/Instance Profile automaticamente na EC2.
sessao = boto3.Session()
s3 = sessao.client("s3")


# ============================================================
# 2. CARREGAR MODELO ARCFACE
# ============================================================

def carregar_modelo():
    logger.info("Carregando modelo ArcFace: %s", MODELO)

    modelo = FaceAnalysis(
        name=MODELO,
        providers=["CPUExecutionProvider"]
    )
    modelo.prepare(
        ctx_id=-1,
        det_size=(TAMANHO_DETECCAO, TAMANHO_DETECCAO)
    )

    logger.info("Modelo ArcFace carregado.")
    return modelo


# ============================================================
# 3. LISTAR OBJETOS NO S3
# ============================================================

def listar_objetos(bucket, prefixo, extensoes=None):
    objetos = []
    paginator = s3.get_paginator("list_objects_v2")

    for pagina in paginator.paginate(Bucket=bucket, Prefix=prefixo):
        for objeto in pagina.get("Contents", []):
            chave = objeto["Key"]

            if extensoes is None or chave.lower().endswith(extensoes):
                objetos.append(objeto)

    return sorted(objetos, key=lambda item: item["Key"])


def baixar_bytes_s3(bucket, chave):
    resposta = s3.get_object(Bucket=bucket, Key=chave)
    return resposta["Body"].read()


def baixar_imagem_s3(bucket, chave):
    conteudo = baixar_bytes_s3(bucket, chave)
    array = np.frombuffer(conteudo, dtype=np.uint8)
    imagem = cv2.imdecode(array, cv2.IMREAD_COLOR)

    if imagem is None:
        raise ValueError(f"Não foi possível decodificar s3://{bucket}/{chave}")

    return imagem


# ============================================================
# 4. CARREGAR IMAGENS DE REFERÊNCIA DA NUVEM
# ============================================================

def carregar_referencia(modelo):
    """Gera embeddings dos recortes Child/Missing definidos pelas labels YOLO.

    Cada imagem em missing_database/child/images/ deve ter um .txt de mesmo
    nome-base em missing_database/child/labels/. Classes 1 e 2 são Child/Missing.
    A pasta missing_database/no_child/ não é consultada.
    """
    objetos = listar_objetos(BUCKET_RAW, PASTA_REFERENCIA, EXTENSOES_IMAGEM)
    if not objetos:
        raise ValueError(
            f"Nenhuma imagem de referência encontrada em s3://{BUCKET_RAW}/{PASTA_REFERENCIA}"
        )

    referencias = []
    for objeto in objetos:
        chave = objeto["Key"]
        nome_base = os.path.splitext(os.path.basename(chave))[0]
        chave_label = PASTA_LABEL_REFERENCIA.rstrip("/") + "/" + nome_base + ".txt"
        try:
            imagem = baixar_imagem_s3(BUCKET_RAW, chave)
            altura, largura = imagem.shape[:2]
            texto_label = baixar_bytes_s3(BUCKET_RAW, chave_label).decode("utf-8-sig")

            for indice, linha in enumerate(texto_label.splitlines(), start=1):
                partes = linha.strip().split()
                if not partes:
                    continue
                if len(partes) != 5:
                    logger.warning("Label inválida %s linha %d", chave_label, indice)
                    continue
                try:
                    class_id = int(float(partes[0]))
                    xc, yc, wn, hn = map(float, partes[1:])
                except ValueError:
                    logger.warning("Valores inválidos em %s linha %d", chave_label, indice)
                    continue
                # O app.py desta versão grava labels como:
                # class_id x y w h, com coordenadas em PIXELS.
                # Também aceitamos labels YOLO normalizadas (0 a 1),
                # para manter compatibilidade com bases anteriores.
                if class_id not in (1, 2) or wn <= 0 or hn <= 0:
                    continue

                if all(0 <= valor <= 1 for valor in (xc, yc, wn, hn)):
                    # Formato YOLO normalizado: centro_x, centro_y, largura, altura.
                    x1 = int((xc - wn / 2) * largura)
                    y1 = int((yc - hn / 2) * altura)
                    x2 = int((xc + wn / 2) * largura)
                    y2 = int((yc + hn / 2) * altura)
                else:
                    # Formato gerado pelo app.py: x, y, largura, altura em pixels.
                    x1 = int(xc)
                    y1 = int(yc)
                    x2 = int(xc + wn)
                    y2 = int(yc + hn)

                x1 = max(0, min(x1, largura - 1))
                y1 = max(0, min(y1, altura - 1))
                x2 = max(0, min(x2, largura))
                y2 = max(0, min(y2, altura))
                if x2 <= x1 or y2 <= y1:
                    logger.warning("Bounding box inválida em %s linha %d", chave_label, indice)
                    continue
                recorte = imagem[y1:y2, x1:x2]
                if recorte.size == 0:
                    continue

                rostos = modelo.get(recorte)
                rostos_validos = [r for r in rostos if float(r.det_score) >= CONFIANCA_DETECCAO]
                if not rostos_validos:
                    logger.warning("ArcFace não encontrou rosto em %s linha %d", chave_label, indice)
                    continue
                rosto = max(rostos_validos, key=lambda r: (r.bbox[2]-r.bbox[0]) * (r.bbox[3]-r.bbox[1]))
                referencias.append({
                    "key": chave,
                    "label_key": chave_label,
                    "nome": f"{nome_base}_child_{indice}",
                    "embedding": rosto.normed_embedding
                })

        except Exception:
            logger.exception("Falha ao processar imagem/label de referência: %s | %s", chave, chave_label)

    if not referencias:
        raise ValueError("Nenhum embedding válido foi gerado a partir das imagens e labels YOLO em missing_database/child/.")
    logger.info("Total de embeddings de referência válidos: %d", len(referencias))
    return referencias


# ============================================================
# 5. CALCULAR SIMILARIDADE
# ============================================================

def calcular_similaridade(embedding_referencia, embedding_comparacao):
    similaridade = np.dot(
        embedding_referencia,
        embedding_comparacao
    )
    return float(similaridade)


# ============================================================
# 6. PROCESSAR CAIXAS COM ARCFACE
# ============================================================

def eh_crianca(box):
    categoria = str(
        box.get("category", box.get("classe_nome", ""))
    ).strip().lower()

    # Compatível com o mapeamento usado no app.py:
    # Child e Missing são tratados como crianças.
    return categoria in (
        "child", "missing", "criança", "crianca",
        "desaparecida", "desaparecido"
    )


def obter_coordenadas(box, largura_imagem, altura_imagem):
    # app.py salva x, y, w, h.
    if all(campo in box for campo in ("x", "y", "w", "h")):
        x1 = int(box["x"])
        y1 = int(box["y"])
        x2 = x1 + int(box["w"])
        y2 = y1 + int(box["h"])

    # Compatibilidade com estruturas x1/y1/x2/y2.
    elif all(campo in box for campo in ("x1", "y1", "x2", "y2")):
        x1, y1, x2, y2 = (
            int(box["x1"]), int(box["y1"]),
            int(box["x2"]), int(box["y2"])
        )
    else:
        raise ValueError(f"Formato de caixa YOLO não reconhecido: {box}")

    x1 = max(0, min(x1, largura_imagem - 1))
    y1 = max(0, min(y1, altura_imagem - 1))
    x2 = max(0, min(x2, largura_imagem))
    y2 = max(0, min(y2, altura_imagem))

    return x1, y1, x2, y2


def processar_caixas(imagem, caixas, modelo, referencias):
    altura, largura = imagem.shape[:2]
    resultados = []

    for indice, caixa_original in enumerate(caixas, start=1):
        caixa = dict(caixa_original)
        resultado = {
            "caixa": caixa,
            "arcface_status": "NAO PROCESSADO",
            "similaridade": None,
            "similaridade_percentual": None,
            "matched_reference": None
        }

        if not eh_crianca(caixa):
            resultado["arcface_status"] = "NAO PROCESSADO - ADULTO"
            resultados.append(resultado)
            continue

        x1, y1, x2, y2 = obter_coordenadas(
            caixa, largura, altura
        )

        resultado["caixa"]["x1"] = x1
        resultado["caixa"]["y1"] = y1
        resultado["caixa"]["x2"] = x2
        resultado["caixa"]["y2"] = y2

        recorte = imagem[y1:y2, x1:x2]

        if recorte.size == 0:
            resultado["arcface_status"] = "RECORTE INVALIDO"
            resultados.append(resultado)
            continue

        rostos = modelo.get(recorte)
        rostos_validos = [
            rosto for rosto in rostos
            if float(rosto.det_score) >= CONFIANCA_DETECCAO
        ]

        if not rostos_validos:
            resultado["arcface_status"] = "SEM ROSTO"
            resultados.append(resultado)
            continue

        rosto = max(
            rostos_validos,
            key=lambda r: (
                (r.bbox[2] - r.bbox[0]) *
                (r.bbox[3] - r.bbox[1])
            )
        )

        embedding_comparacao = rosto.normed_embedding
        melhor_similaridade = -1.0
        melhor_referencia = None

        for referencia in referencias:
            similaridade = calcular_similaridade(
                referencia["embedding"],
                embedding_comparacao
            )

            if similaridade > melhor_similaridade:
                melhor_similaridade = similaridade
                melhor_referencia = referencia

        resultado["similaridade"] = melhor_similaridade
        resultado["similaridade_percentual"] = round(
            melhor_similaridade * 100, 2
        )

        if melhor_similaridade >= LIMIAR:
            resultado["arcface_status"] = "MATCH"
            resultado["matched_reference"] = {
                "nome": melhor_referencia["nome"],
                "key": melhor_referencia["key"]
            }
        else:
            resultado["arcface_status"] = "SEM MATCH"

        resultados.append(resultado)

        logger.info(
            "Caixa %d: %s | similaridade %.2f%%",
            indice,
            resultado["arcface_status"],
            melhor_similaridade * 100
        )

    return resultados


# ============================================================
# 7. DESENHAR CAIXAS E RESULTADOS
# ============================================================

def desenhar_texto_com_fundo(imagem, texto, posicao, cor_fundo):
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    escala = 0.65
    espessura = 2
    x, y = posicao

    (largura_texto, altura_texto), _ = cv2.getTextSize(
        texto, fonte, escala, espessura
    )

    x = max(0, min(x, imagem.shape[1] - largura_texto - 10))
    y = max(altura_texto + 10, min(y, imagem.shape[0] - 4))

    cv2.rectangle(
        imagem,
        (x, y - altura_texto - 8),
        (x + largura_texto + 8, y + 4),
        cor_fundo,
        -1
    )

    cv2.putText(
        imagem,
        texto,
        (x + 4, y - 2),
        fonte,
        escala,
        (255, 255, 255),
        espessura,
        cv2.LINE_AA
    )


def gerar_imagem_anotada(imagem, resultados):
    imagem_anotada = imagem.copy()

    for resultado in resultados:
        caixa = resultado["caixa"]
        status = resultado["arcface_status"]

        x1, y1, x2, y2 = obter_coordenadas(
            caixa,
            imagem.shape[1],
            imagem.shape[0]
        )

        if status == "MATCH":
            cor = (0, 200, 0)
        elif status == "SEM MATCH":
            cor = (0, 0, 220)
        elif status == "NAO PROCESSADO - ADULTO":
            cor = (150, 150, 150)
        elif status == "SEM ROSTO":
            cor = (0, 165, 255)
        else:
            cor = (0, 200, 255)

        cv2.rectangle(imagem_anotada, (x1, y1), (x2, y2), cor, 3)

        categoria = str(
            caixa.get("category", caixa.get("classe_nome", "DETECCAO"))
        )
        desenhar_texto_com_fundo(
            imagem_anotada,
            f"YOLO: {categoria}",
            (x1, y1 - 35),
            (70, 70, 70)
        )

        if resultado["similaridade_percentual"] is not None:
            texto = (
                f'{status}: '
                f'{resultado["similaridade_percentual"]:.2f}%'
            )
        else:
            texto = status

        desenhar_texto_com_fundo(
            imagem_anotada,
            texto,
            (x1, y1),
            cor
        )

    return imagem_anotada


# ============================================================
# 8. SALVAR RESULTADOS NO S3
# ============================================================

def salvar_bytes_s3(bucket, chave, conteudo, content_type):
    s3.put_object(
        Bucket=bucket,
        Key=chave,
        Body=conteudo,
        ContentType=content_type
    )


def processar_json_deteccao(objeto_json, modelo, referencias):
    chave_json = objeto_json["Key"]
    dados = json.loads(
        baixar_bytes_s3(BUCKET_TRUSTED, chave_json).decode("utf-8")
    )

    chave_imagem = dados.get("key_imagem")

    if not chave_imagem:
        logger.warning("JSON sem key_imagem: %s", chave_json)
        return None

    imagem = baixar_imagem_s3(BUCKET_RAW, chave_imagem)
    caixas = dados.get("boxes", [])

    resultados = processar_caixas(
        imagem,
        caixas,
        modelo,
        referencias
    )

    imagem_anotada = gerar_imagem_anotada(imagem, resultados)

    sucesso, buffer = cv2.imencode(".jpg", imagem_anotada)
    if not sucesso:
        raise RuntimeError("Falha ao codificar imagem anotada.")

    nome_base = os.path.splitext(os.path.basename(chave_json))[0]
    chave_imagem_anotada = (
        f"{PASTA_IMAGENS_MATCH.rstrip('/')}/{nome_base}_arcface.jpg"
    )
    chave_resultado = (
        f"{PASTA_RESULTADOS.rstrip('/')}/{nome_base}.json"
    )

    salvar_bytes_s3(
        BUCKET_RAW,
        chave_imagem_anotada,
        buffer.tobytes(),
        "image/jpeg"
    )

    matches = [
        resultado for resultado in resultados
        if resultado["arcface_status"] == "MATCH"
    ]

    dados_resultado = {
        "source_detection_key": chave_json,
        "source_image_key": chave_imagem,
        "annotated_image_key": chave_imagem_anotada,
        "boxes": resultados,
        "num_boxes": len(resultados),
        "num_children": sum(
            1 for resultado in resultados
            if eh_crianca(resultado["caixa"])
        ),
        "num_matches": len(matches),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    salvar_bytes_s3(
        BUCKET_TRUSTED,
        chave_resultado,
        json.dumps(
            dados_resultado,
            ensure_ascii=False
        ).encode("utf-8"),
        "application/json"
    )

    return dados_resultado


# ============================================================
# 9. GERAR CSV DE MATCHES E ENVIAR PARA O S3
# ============================================================

def gerar_log_matches(registros):
    campos = [
        "imagem",
        "yolo_classe",
        "x1",
        "y1",
        "x2",
        "y2",
        "similaridade_percentual",
        "resultado",
        "imagem_anotada"
    ]

    arquivo = io.StringIO()
    escritor = csv.DictWriter(arquivo, fieldnames=campos)
    escritor.writeheader()
    escritor.writerows(registros)

    salvar_bytes_s3(
        BUCKET_TRUSTED,
        ARQUIVO_LOG_MATCH,
        arquivo.getvalue().encode("utf-8-sig"),
        "text/csv"
    )

    logger.info(
        "Log de matches salvo em s3://%s/%s",
        BUCKET_TRUSTED,
        ARQUIVO_LOG_MATCH
    )


def obter_modelo_e_referencias():
    modelo = carregar_modelo()
    referencias = carregar_referencia(modelo)

    return modelo, referencias

def obter_referencias(modelo):
    referencias = carregar_referencia(modelo)
    return referencias

def verificar_deteccoes_yolo(dados, imagem, modelo, referencias):
    chave_json = dados.get("Key", "")
    chave_imagem = dados.get("Key_imagem", "")
    caixas = dados.get("boxes", [])

    imagem_cv2 = cv2.cvtColor(np.array(imagem), cv2.IMREAD_COLOR)

    resultados = processar_caixas(
        imagem_cv2,
        caixas,
        modelo,
        referencias
    )

    imagem_anotada = gerar_imagem_anotada(imagem_cv2, resultados)

    sucesso, buffer = cv2.imencode(".jpg", imagem_anotada)
    if not sucesso:
        raise RuntimeError("Falha ao codificar imagem anotada.")

    nome_base = os.path.splitext(os.path.basename(chave_json))[0]
    chave_imagem_anotada = (
        f"{PASTA_IMAGENS_MATCH.rstrip('/')}/{nome_base}_arcface.jpg"
    )
    chave_resultado = (
        f"{PASTA_RESULTADOS.rstrip('/')}/{nome_base}.json"
    )

    salvar_bytes_s3(
        BUCKET_RAW,
        chave_imagem_anotada,
        buffer.tobytes(),
        "image/jpeg"
    )

    matches = [
        resultado for resultado in resultados
        if resultado["arcface_status"] == "MATCH"
    ]

    dados_resultado = {
        "source_detection_key": chave_json,
        "source_image_key": chave_imagem,
        "annotated_image_key": chave_imagem_anotada,
        "boxes": resultados,
        "num_boxes": len(resultados),
        "num_children": sum(
            1 for resultado in resultados
            if eh_crianca(resultado["caixa"])
        ),
        "num_matches": len(matches),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    salvar_bytes_s3(
        BUCKET_TRUSTED,
        chave_resultado,
        json.dumps(
            dados_resultado,
            ensure_ascii=False
        ).encode("utf-8"),
        "application/json"
    )

    return resultados



# ============================================================
# 10. EXECUÇÃO PRINCIPAL
# ============================================================

def main():
    logger.info("Iniciando processamento ArcFace na AWS.")

    modelo = carregar_modelo()
    referencias = carregar_referencia(modelo)

    objetos_json = listar_objetos(
        BUCKET_TRUSTED,
        PASTA_DETECCOES,
        (".json",)
    )

    if not objetos_json:
        logger.warning(
            "Nenhum JSON encontrado em s3://%s/%s",
            BUCKET_TRUSTED,
            PASTA_DETECCOES
        )
        return

    registros_matches = []
    total_processados = 0

    for objeto in objetos_json:
        try:
            resultado = processar_json_deteccao(
                objeto,
                modelo,
                referencias
            )

            if resultado is None:
                continue

            total_processados += 1

            for item in resultado["boxes"]:
                if item["arcface_status"] != "MATCH":
                    continue

                caixa = item["caixa"]
                registros_matches.append({
                    "imagem": resultado["source_image_key"],
                    "yolo_classe": caixa.get(
                        "category",
                        caixa.get("classe_nome", "")
                    ),
                    "x1": caixa.get("x1"),
                    "y1": caixa.get("y1"),
                    "x2": caixa.get("x2"),
                    "y2": caixa.get("y2"),
                    "similaridade_percentual": item[
                        "similaridade_percentual"
                    ],
                    "resultado": "MATCH",
                    "imagem_anotada": resultado["annotated_image_key"]
                })

        except Exception:
            logger.exception(
                "Erro ao processar detecção: %s",
                objeto["Key"]
            )

    gerar_log_matches(registros_matches)

    logger.info("=" * 55)
    logger.info("PROCESSAMENTO FINALIZADO")
    logger.info("JSONs processados: %d", total_processados)
    logger.info("Total de matches: %d", len(registros_matches))
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
