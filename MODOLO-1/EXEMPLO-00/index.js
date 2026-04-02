import * as tf from '@tensorflow/tfjs';

async function trainModel(inputXs, outputYs){
    // inputXs: tensor 2D de entradas (features) para treinar o modelo.
    //          cada linha representa um exemplo, cada coluna uma feature.
    // outputYs: tensor 2D de labels (target), one-hot encoded.
    //           cada linha corresponde à saída do exemplo na mesma posição de inputXs.
    // Retorna: modelo treinado pronto para inferência com model.predict().

    const model = tf.sequential()

    // inputShape = tamanho do array de features por exemplo (7 colunas)
    // units = quantidade de neurônios na camada oculta (mais neurônios = mais capacidade)
    // activation = função de ativação da camada (relu para não linearidade)
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu'}))

    // Saida: 3 neuronios
    // um para cada categoria (premium...)
    // softmax normaliza a saida em probabilidades
    model.add(tf.layers.dense({units: 3, activation: 'softmax'}))

    // treinamento da rede:
    // model.compile() prepara o modelo para o treinamento:
    // - optimizer: como os pesos são atualizados em cada passo (adam é recomendado para a maioria dos casos)
    // - loss: função de perda usada para medir o erro entre predição e verdade (categoricalCrossentropy para classificação multiclasse)
    // - metrics: métricas de avaliação calculadas a cada época (accuracy informa proporção correta)
    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    })

    // model.fit() executa de fato o treinamento:
    // - inputXs: features de entrada
    // - outputYs: one-hot encoded labels de saída
    // - epochs: número de passadas completas sobre os dados
    // - shuffle: embaralha o dataset a cada época para generalizar melhor
    // - verbose: modo de exibição de log (0 = silencioso)
    // - callbacks: funções chamadas durante o treinamento (aqui, log a cada 20 epochs)
    await model.fit(inputXs, outputYs, { epochs: 100, shuffle: true, verbose: 0,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if ((epoch + 1) % 20 === 0) {
                    console.log(`Epoch ${epoch + 1}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc.toFixed(4)}`);
                }
            }
        }
     })
    return model
} 
// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [0.33, 1, 0, 0, 1, 0, 0], // Erick
//     [0, 0, 1, 0, 0, 1, 0],    // Ana
//     [1, 0, 0, 1, 0, 0, 1]     // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

;(async () => {
    const model = await trainModel(inputXs, outputYs)
    console.log('Modelo treinado com sucesso.')

    const testInput = tf.tensor2d([[0.5, 0, 1, 0, 0, 1, 0]])
    const prediction = model.predict(testInput)
    prediction.print()
})();