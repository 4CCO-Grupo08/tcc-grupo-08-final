# tcc-grupo-08-final
Repositório para projeto de TCC - 4CCO - 2026 - Grupo 08 - São Paulo Tech School

### Abordagem Experimental para Identificação Infantil: Reconhecimento Facial no Contexto de Desaparecimentos

Este repositório contém modelos treinados e arquivos para deploy de back-end do sistema em nuvem AWS para execução do projeto, e MVP de front-end para execução em conjunto com o back-end.

---

### Datasets empregados

Os seguintes datasets foram utilizados para treinamento dos modelos Haar, MLP, CNN e YOLO, obtidos a partir do Roboflow Universe.

1. ROBOFLOW. Adult Child Computer Vision Dataset. San Francisco: Roboflow, 2026.
Disponível em: https://universe.roboflow.com/invoice-detector/adult-child-vrt1p.
Acesso em: 25 jun. 2026

2. ROBOFLOW. Landscape Computer Vision Model. San Francisco: Roboflow, 2026.
Disponível em: https://universe.roboflow.com/yolov5-lypqn/landscape-r0p8f.
Acesso em: 01 jul. 2026.

3. ROBOFLOW. Child Adult Classifier Computer Vision Model. San Francisco: Roboflow, 2026.
Disponível em: https://universe.roboflow.com/object-detection-8gcrk/child-adult-classifier.
Acesso em: 20 set. 2026.

4. ROBOFLOW. Landscape Computer Vision Model. San Francisco: Roboflow, 2026.
Disponível em: https://universe.roboflow.com/ambition/landscape-zbtdr.
Acesso em: 20 set. 2026.

---

Para uso em conjunto com os arquivos de treinamento de modelos, os datasets 1 e 2 devem ser baixados nos seguintes locais neste repositório:

/datasets/coco/raw/
(com anotações em formato coco.json para modelos Haar, MLP e CNN)

/datasets/yolo/
(com anotações em formato para YOLO26, para modelos YOLO)

---

Para validação deduplicada empregada com modelo CNN, os datasets 3 e 4 devem ser baixados em:

/datasets/coco/validacao-deduplicada/


---

Para modelos de análise preditiva, foi utilizada a base de dados Myosotis:

5. FERREIRA, Raul da Silva; OLIVEIRA, Carlos Gustavo de; LIMA, Alexandre Albuquerque
Barbosa. Myosotis: um sistema de informação aplicado ao problema das pessoas desaparecidas.
In: SIMPÓSIO BRASILEIRO DE SISTEMAS DE INFORMAÇÃO, 14., 2018, Caxias do
Sul. Anais […]. Porto Alegre: Sociedade Brasileira de Computação, 2018.


A mesma deve ser baixada em formato excel no seguinte local:

/datasets/myosotis

---

### Uso dos modelos treinados para o projeto

Os modelos Haar, MLP, CNN e YOLO descritos no projeto estão disponíveis em arquivos .zip, presentes nas respectivas pasta.

Para utilizar os mesmos, descompacte os arquivos, dentro de pastas "/modelos", dentro da respectiva pasta.

---

### Deploy da arquitetura

É fornecido um arquivo .yaml, para uso uso na ferramenta CloudFormation da AWS, para subida inicial da infraestrutura inicial do projeto

Comandos auxiliares para execução e manutenção da infraestrutura estão presentes no final deste arquivo .yaml