# Face Recognition JS

Projeto simples de reconhecimento facial que roda **100% no navegador**, sem precisar de backend. Dado uma foto de referência, ele usa a câmera do computador para detectar rostos em tempo real e diz se a pessoa na câmera é a mesma da foto ou não.

## Como Funciona

Para testar, troque a reference.jpg por uma foto sua. Não esqueça de manter o mesmo nome do arquivo.


O projeto usa três bibliotecas do TensorFlow.js carregadas via CDN:

1. **BlazeFace** — modelo leve de detecção facial. Ele analisa cada frame do vídeo da câmera e localiza o rosto (coordenadas do retângulo).
2. **MobileNet** — rede neural pré-treinada usada para extrair um vetor de características (embedding) tanto do rosto detectado na câmera quanto da imagem de referência.
3. **TensorFlow.js** — runtime que executa os modelos de machine learning direto no browser usando WebGL.

### Fluxo

1. Os modelos BlazeFace e MobileNet são carregados.
2. A câmera do usuário é ativada via `getUserMedia`.
3. A imagem de referência (`reference.jpg`) é processada e seu embedding é gerado.
4. A cada frame do vídeo:
   - O BlazeFace detecta um rosto.
   - O rosto é recortado e redimensionado para 224x224.
   - O MobileNet gera o embedding desse rosto.
   - A **similaridade de cosseno** entre o embedding da referência e o do rosto detectado é calculada.
   - Se a similaridade for maior que o limiar (0.9), exibe **MATCH** 😎. Caso contrário, exibe **NO MATCH** ❌.

## Pré-requisitos

- Um navegador moderno (Chrome, Firefox, Edge)
- Node.js instalado (apenas para usar o `npx`)
- Uma imagem `reference.jpg` na raiz do projeto (a foto da pessoa/objeto que você quer reconhecer)

## Como Rodar

```bash
npx serve
```

Isso vai subir um servidor local. Abra o endereço exibido no terminal (geralmente `http://localhost:3000`) e permita o acesso à câmera quando solicitado.

## Estrutura

```
├── index.html       # Página principal com vídeo e status
├── app.js           # Lógica de detecção e reconhecimento facial
├── reference.jpg    # Imagem de referência para comparação
└── package.json     # Metadados do projeto
```

## Autor

Eng. Carlos Eduardo Ferreiro Corrêa
