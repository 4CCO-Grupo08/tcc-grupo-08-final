from ultralytics import YOLO

'''
Treinamento do modelo, utilizando o YOLO26n como base e os datasets de treino e validação.
Script para execução dentro de ambiente WSL, a fim de permitir uso de GPUs para aceleração
de treinamento.
'''

otimizadores = [
    'auto',
    'SGD',
    'Adam',
    'Adamax',
    'RMSProp'
]


for otimizador in otimizadores:
    # Cria um novo modelo YOLO de raiz
    model = YOLO("yolo26n.yaml")

    # Carrega um modelo YOLO pré-treinado (recomendado para o treino)
    model = YOLO("yolo26n.pt")

    # Treina o modelo com o conjunto de dados 'coco8.yaml' durante 3 épocas
    results = model.train(data="../datasets/yolo/data.yaml", epochs=100, optimizer=otimizador, patience=20, dropout=0.2,
                          project="../modelos", name=f"100epochs_dropout_{otimizador}_TESTE")

    # Avalia o desempenho do modelo no conjunto de validação
    results = model.val()

    # Exporta o modelo para o formato ONNX
    success = model.export(format="onnx")