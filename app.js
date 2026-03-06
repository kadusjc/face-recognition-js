// ========== ELEMENTOS DO DOM ==========
// Pega os elementos HTML que vamos manipular:
// - video: tag <video> que vai mostrar a câmera ao vivo
// - statusText: tag <h1> que exibe o estado atual ("loading...", "MATCH", "NO MATCH")
// - referenceImage: tag <img> com a foto de referência (reference.jpg)
const video = document.getElementById("video")
const statusText = document.getElementById("status")
const referenceImage = document.getElementById("reference")

// ========== VARIÁVEIS GLOBAIS ==========
let blazeModel         // modelo BlazeFace (detecta rostos)
let mobileNet          // modelo MobileNet (extrai características)
let referenceEmbedding // vetor de características da imagem de referência

// Limiar de similaridade: quanto maior, mais restrito.
// Exemplo: 0.7 = os vetores precisam ser pelo menos 60% parecidos para ser considerado MATCH.
const THRESHOLD = 0.67

// ========== setupCamera ==========
// Liga a câmera do usuário e conecta ao elemento <video>.
//
// Passo a passo:
// 1. Chama navigator.mediaDevices.getUserMedia({ video: true })
//    → O navegador pede permissão ao usuário para acessar a câmera.
//    → Retorna um "stream" (fluxo de vídeo ao vivo).
//
// 2. Conecta o stream ao elemento <video> (video.srcObject = stream)
//    → Agora o <video> mostra a imagem da câmera em tempo real.
//
// 3. Retorna uma Promise que resolve quando os metadados do vídeo carregam
//    → Garante que o vídeo já tem dimensões (largura/altura) antes de prosseguir.
//    → Exemplo: sem isso, tentar ler pixels do vídeo poderia dar erro porque
//      o frame ainda não estaria disponível.
async function setupCamera() {

    const stream = await navigator.mediaDevices.getUserMedia({
        video: true
    })

    video.srcObject = stream

    return new Promise(resolve => {
        video.onloadedmetadata = () => {
            resolve(video)
        }
    })
}

// ========== loadModels ==========
// Carrega os dois modelos de inteligência artificial que vamos usar.
//
// Passo a passo:
// 1. Carrega o BlazeFace (blazeface.load())
//    → Modelo leve (~400KB) que detecta ONDE tem um rosto na imagem.
//    → Retorna coordenadas do retângulo ao redor do rosto.
//    → Exemplo de saída: { topLeft: [100, 50], bottomRight: [250, 200] }
//
// 2. Carrega o MobileNet (mobilenet.load())
//    → Rede neural pré-treinada com milhões de imagens (ImageNet).
//    → Usamos ela para transformar uma imagem em um vetor numérico (embedding)
//      que representa as características visuais daquela imagem.
//    → Exemplo: uma foto de rosto vira algo como [0.23, -0.45, 0.67, ...] (1024 números).
async function loadModels() {

    statusText.innerText = "Loading BlazeFace..."
    blazeModel = await blazeface.load()

    statusText.innerText = "Loading MobileNet..."
    mobileNet = await mobilenet.load()

}

// ========== getEmbedding ==========
// Dado um tensor (imagem em formato numérico), extrai o "embedding" dela usando o MobileNet.
//
// O que é um embedding?
// → É um vetor de números que resume as características visuais da imagem.
// → Imagens parecidas geram embeddings parecidos.
// → Exemplo:
//    Foto A do João → [0.23, -0.45, 0.67, ...]
//    Foto B do João → [0.25, -0.43, 0.65, ...]  ← muito parecido!
//    Foto do Pedro  → [0.80, 0.12, -0.33, ...]  ← bem diferente
//
// Passo a passo:
// 1. Chama mobileNet.infer(tensor, true)
//    → O segundo parâmetro "true" significa: retorne o embedding (camada interna),
//      NÃO a classificação final (ex: "gato", "cachorro").
// 2. Retorna o tensor do embedding.
function getEmbedding(tensor){

    const embedding = mobileNet.infer(tensor, true)

    return embedding
}

// ========== cosineSimilarity ==========
// Calcula a similaridade de cosseno entre dois vetores (embeddings).
//
// O que é similaridade de cosseno?
// → Mede o "ângulo" entre dois vetores. Vai de -1 a 1.
// → 1 = idênticos, 0 = sem relação, -1 = opostos.
// → Exemplo:
//    a = [1, 0, 0], b = [1, 0, 0] → similaridade = 1.0 (iguais)
//    a = [1, 0, 0], b = [0, 1, 0] → similaridade = 0.0 (sem relação)
//
// Fórmula: cos(θ) = (a · b) / (||a|| * ||b||)
//
// Passo a passo:
// 1. tf.mul(a, b) → multiplica elemento a elemento. Ex: [1,2] * [3,4] = [3,8]
// 2. tf.sum(...)  → soma tudo. Ex: 3 + 8 = 11. Esse é o produto escalar (dot product).
// 3. tf.norm(a)   → calcula a "magnitude" (tamanho) do vetor a. Ex: ||[3,4]|| = 5
// 4. tf.norm(b)   → idem para b.
// 5. dot / (norma * normb) → divide o produto escalar pelo produto das magnitudes.
// 6. .dataSync()[0] → extrai o número JavaScript do tensor.
//
// tf.tidy() garante que todos os tensores intermediários sejam liberados da memória.
function cosineSimilarity(a,b){

    return tf.tidy(() => {
        const dot = tf.sum(tf.mul(a,b))

        const norma = tf.norm(a)
        const normb = tf.norm(b)

        const similarity = dot.div(norma.mul(normb))

        return similarity.dataSync()[0]
    })
}

//1. tf.browser.fromPixels(video) (linha 232)
//O elemento <video> do HTML é um objeto "vivo" — a cada instante ele contém o frame atual da câmera. Quando você passa esse elemento para tf.browser.fromPixels(), o TensorFlow.js lê o frame que está sendo exibido naquele exato momento e converte em um tensor 3D [altura, largura, 3] (RGB).

//Ou seja, ele não "captura todos os frames" de uma vez. Ele tira uma "foto instantânea" do vídeo toda vez que essa linha é executada.

//2. requestAnimationFrame(detectLoop) (linha 261)
//Essa chamada no final do detectLoop é o que cria o loop. Ela pede ao navegador: "na próxima vez que for renderizar um frame na tela (~60fps), execute detectLoop de novo".
//Aguarda a imagem de referencia ser carregada antes de prosseguir. Isso é importante porque o createReferenceEmbedding depende dessa imagem para gerar o embedding de referência. Se tentarmos criar o embedding antes da imagem estar pronta, daria erro porque não haveria pixels para processar.
function waitForReferenceImage() {
    return new Promise((resolve, reject) => {
        if (referenceImage.complete && referenceImage.naturalWidth > 0) {
            resolve()
        } else {
            referenceImage.onload = () => resolve()
            referenceImage.onerror = () => reject(new Error("Não foi possível carregar reference.jpg"))
        }
    })
}


// ========== createReferenceEmbedding ==========
// Processa a imagem de referência (reference.jpg) e gera o embedding dela.
// Esse embedding será comparado com cada rosto detectado na câmera.

//
// Passo a passo:
// 1. tf.browser.fromPixels(referenceImage)
//    → Converte a tag <img> em um tensor 3D [altura, largura, 3].
//    → Os 3 canais são R, G, B. Cada valor vai de 0 a 255.
//    → Exemplo: uma imagem 200x150 vira um tensor de shape [150, 200, 3].
//
// 2. .resizeNearestNeighbor([224, 224])
//    → Redimensiona para 224x224 pixels (tamanho que o MobileNet espera).
//
// 3. .toFloat()
//    → Converte os valores de int32 para float32 (exigido pelo modelo).
//
// 4. .expandDims()
//    → Adiciona uma dimensão extra no início: [224,224,3] → [1,224,224,3].
//    → O "1" representa o batch size (estamos processando 1 imagem por vez).
//
// 5. getEmbedding(imgTensor) → gera o vetor de características dessa imagem.
// 6. imgTensor.dispose() → libera o tensor da memória (não precisamos mais dele).

async function createReferenceEmbedding(){

    const imgTensor = tf.tidy(() =>
        tf.browser.fromPixels(referenceImage)
            .resizeNearestNeighbor([224,224])
            .toFloat()
            .expandDims()
    )

    referenceEmbedding = getEmbedding(imgTensor)
    imgTensor.dispose()

}

// ========== detectLoop ==========
// Loop principal de detecção. Roda a cada frame do vídeo usando requestAnimationFrame.
//
// Passo a passo por frame:
// 1. blazeModel.estimateFaces(video, false)
//    → Analisa o frame atual do vídeo e retorna uma lista de rostos detectados.
//    → "false" = retornar coordenadas simples (sem pontos de referência detalhados).
//    → Exemplo de retorno: [{ topLeft: [120, 80], bottomRight: [280, 260] }]
//    → Se não encontrar nenhum rosto, retorna [].
//
// 2. Se encontrou pelo menos 1 rosto:
//    a) Extrai as coordenadas do primeiro rosto detectado.
//       → startX, startY = canto superior esquerdo
//       → endX, endY = canto inferior direito
//       → width, height = dimensões do retângulo do rosto
//       → Exemplo: startX=120, startY=80, width=160, height=180
//
//    b) tf.browser.fromPixels(video) → converte o frame do vídeo em tensor.
//
//    c) frame.slice([startY, startX, 0], [height, width, 3])
//       → Recorta SOMENTE a região do rosto do frame completo.
//       → Exemplo: de um frame 640x480, recorta só os 160x180 pixels do rosto.
//
//    d) Redimensiona o rosto recortado para 224x224, converte para float,
//       e adiciona dimensão de batch (igual ao createReferenceEmbedding).
//
//    e) Gera o embedding do rosto detectado na câmera.
//
//    f) Compara com o referenceEmbedding usando similaridade de cosseno.
//       → Se > 0.9 → exibe "MATCH 😎"  (é a mesma pessoa/objeto!)
//       → Se ≤ 0.9 → exibe "NO MATCH ❌" (não é a mesma pessoa/objeto)
//
//    g) Libera todos os tensores usados neste frame (dispose) para não vazar memória.
//
// 3. requestAnimationFrame(detectLoop)
//    → Agenda a próxima execução para o próximo frame do navegador (~60fps).
//    → Cria um loop contínuo de detecção em tempo real.
async function detectLoop(){

    const predictions = await blazeModel.estimateFaces(video,false)

    if(predictions.length > 0){

        const face = predictions[0]

        // Converte o frame atual do vídeo em tensor [altura, largura, 3]
        const frame = tf.browser.fromPixels(video)

        // Pega as dimensões reais do frame. Ex: frameH=480, frameW=640
        const [frameH, frameW] = frame.shape

        // O BlazeFace retorna coordenadas decimais (ex: 120.7, 496.81) que podem
        // ultrapassar os limites do frame. Precisamos:
        // - Math.floor(): arredondar para inteiro (slice() não aceita decimais)
        // - Math.max(0, ...): garantir que o início nunca seja negativo
        //   (rosto parcialmente fora da tela no topo/esquerda)
        // - Math.min(frameW/frameH, ...): garantir que o fim nunca passe do tamanho do frame
        //   (rosto parcialmente fora da tela na base/direita)
        //
        // Exemplo do bug que acontecia SEM essas proteções:
        //   BlazeFace retorna bottomRight[1] = 496.81
        //   Frame tem 480px de altura
        //   → startY(50) + height(446.81) = 496.81 > 480 → ESTOURA!
        //
        // Com a correção:
        //   endY = Math.min(480, Math.floor(496.81)) = Math.min(480, 496) = 480
        //   height = 480 - 50 = 430 → cabe certinho no frame
        const startX = Math.max(0, Math.floor(face.topLeft[0]))
        const startY = Math.max(0, Math.floor(face.topLeft[1]))
        const endX = Math.min(frameW, Math.floor(face.bottomRight[0]))
        const endY = Math.min(frameH, Math.floor(face.bottomRight[1]))

        const width = endX - startX
        const height = endY - startY

        // Segurança extra: se as coordenadas ficaram invertidas ou zeradas
        // (recorte inválido), pula este frame para não dar erro no slice
        if (width <= 0 || height <= 0) {
            frame.dispose()
            requestAnimationFrame(detectLoop)
            return
        }

        const faceTensor = frame.slice(
            [startY,startX,0],
            [height,width,3]
        )

        const resized = tf.tidy(() =>
            tf.image.resizeBilinear(faceTensor,[224,224])
                .toFloat()
                .expandDims()
        )

        const embedding = getEmbedding(resized)

        const similarity = cosineSimilarity(referenceEmbedding, embedding)

        if(similarity > THRESHOLD){
            statusText.innerText = "MATCH 😎"

        } else {
            statusText.innerText = "NO MATCH ❌"

        }

        frame.dispose()
        faceTensor.dispose()
        resized.dispose()
        embedding.dispose()

    }

    requestAnimationFrame(detectLoop)
}

// ========== main ==========
// Função principal que orquestra a inicialização de tudo.
//
// Passo a passo:
// 1. loadModels()              → Carrega BlazeFace + MobileNet (pode levar alguns segundos).
// 2. setupCamera()             → Liga a câmera e espera ela estar pronta.
// 3. createReferenceEmbedding()→ Gera o embedding da foto de referência.
// 4. Atualiza o status para "Running..."
// 5. detectLoop()              → Inicia o loop infinito de detecção frame a frame.
async function main(){

    try {
        await loadModels()
        await setupCamera()
        await waitForReferenceImage()
        await createReferenceEmbedding()

        statusText.innerText = "Running..."
        detectLoop()
    } catch (err) {
        console.error(err)
        statusText.innerText = "Erro: " + err.message
    }
}

main()