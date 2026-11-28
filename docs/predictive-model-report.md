# Relatório do Modelo Preditivo de Queda de Vigilância

## 1. Objetivo

O protótipo estima a probabilidade de uma queda de vigilância iminente a partir
de características espectrais de EEG. A saída operacional é binária:

- `0` — vigilante;
- `1` — considerar pausa / risco de queda de vigilância.

O objetivo não é diagnosticar uma condição médica. O sistema é um protótipo de
monitorização e alerta para investigação, integrado com Quality Gate, motor de
decisão, MQTT, FHIR e dashboard.

## 2. Dados e definição do alvo

O treino utiliza os dados COG-BCI/PVT disponíveis localmente. A versão avaliada
contém 28 participantes, 84 sessões, 7.018 janelas EEG e 2.100 exemplos
positivos (29,9%).

Uma janela recebe o rótulo `vigilance_drop = 1` quando existe pelo menos uma
resposta PVT válida com tempo de reação maior ou igual a 0,5 s entre os cinco
estímulos seguintes. Os cinco ensaios finais de cada sessão são excluídos,
porque não dispõem de horizonte futuro completo.

Cada exemplo usa os oito segundos de EEG imediatamente anteriores ao estímulo
PVT. Assim, o sinal usado para a previsão não inclui EEG posterior ao evento
que define o rótulo.

## 3. Features

São utilizadas 22 features derivadas da decomposição espectral entre 1 e
30 Hz. Elas incluem potências delta, theta, alpha e beta; rácios
alpha/theta e theta/beta; potência total; variabilidade entre canais;
tendência alpha; e potências regionais frontal, central e posterior.

Os canais abrangem três regiões:

- frontal: Fp1, Fp2, F3, F4, F7, F8 e Fz;
- central: FC1, FC2, FC5, FC6, FCz, C3 e C4;
- posterior: P3, P4, Pz, O1, O2 e Oz.

## 4. Calibração individual

Os valores absolutos de potência de EEG variam substancialmente entre pessoas.
Por isso, as primeiras 10 janelas válidas de cada sessão são usadas somente
para calibração. Para cada feature, o sistema calcula a mediana e o desvio
padrão dessas janelas e converte as janelas posteriores em z-score relativo ao
baseline individual.

As 10 janelas de calibração não entram no treino nem na métrica de avaliação.
Na integração online, o estado devolvido é `calibrating` até terminar esta
fase; não é emitido alerta nesse período.

## 5. Modelos comparados e validação

Foram comparados os seguintes classificadores:

1. Regressão Logística, com normalização `StandardScaler` e pesos balanceados;
2. Random Forest, com 400 árvores, `min_samples_leaf=8` e pesos balanceados.

A avaliação usa `GroupKFold` por participante. Em cada fold, os participantes
do teste não são usados no treino. Esta escolha evita que janelas da mesma
pessoa apareçam simultaneamente em treino e teste, uma fonte comum de métricas
excessivamente otimistas em EEG.

O limiar de alerta foi escolhido nas probabilidades out-of-fold para maximizar
recall, exigindo precisão mínima de 40%. Os valores abaixo devem ser entendidos
como resultados exploratórios, pois a seleção do limiar ocorreu nas mesmas
predições out-of-fold apresentadas na tabela; uma avaliação final deverá usar
uma coorte externa ou validação aninhada.

| Modelo | Limiar | Precisão — queda | Recall — queda | Balanced accuracy |
|---|---:|---:|---:|---:|
| Regressão Logística | 0,642 | 41,3% | 2,1% | 50,6% |
| Random Forest | 0,537 | 40,1% | 13,7% | 53,6% |

O Random Forest foi selecionado porque respeitou o limite de precisão e obteve
maior recall e maior balanced accuracy que a Regressão Logística.

Para o modelo selecionado, a matriz de confusão foi:

| Real / predito | Vigilante | Considerar pausa |
|---|---:|---:|
| Vigilante | 4.402 | 302 |
| Queda de vigilância | 1.272 | 202 |

## 6. Artefato e integração no protótipo

O artefato persistido contém o Random Forest, o limiar `0,537`, a lista das
22 features e a configuração de 10 janelas de baseline. No fluxo de execução:

```text
CSV COG-BCI → simulador → Quality Gate → calibração → Random Forest
          → motor de decisão → MQTT/FHIR → dashboard
```

Somente janelas aprovadas pelo Quality Gate seguem para o preditor. O motor de
decisão também exige probabilidade acima de `0,537` durante 30 segundos antes
de disparar um alerta, e aplica período refratário para reduzir fadiga de
alertas.

## 7. Interpretação e limitações

O resultado mostra que o modelo atual é mais adequado como apoio a um alerta de
pausa do que como decisão automática. Com o limiar selecionado, aproximadamente
40% dos alertas correspondem a quedas futuras, mas o modelo ainda identifica
somente 13,7% das quedas rotuladas pelo PVT.

Não se deve comparar diretamente a acurácia de um simulador sintético com estas
métricas. Dados sintéticos costumam possuir uma relação alfa/theta → risco
definida pelo próprio gerador; por isso treino e teste compartilham um padrão
muito mais limpo que o EEG real. O modo sintético continua útil para demonstrar
o pipeline completo, mas não valida desempenho científico.

Limitações principais:

- dataset relativamente pequeno para variabilidade interindividual;
- alvo baseado em PVT futuro, que é uma aproximação operacional de queda de
  vigilância;
- seleção de limiar ainda não validada em coorte externa;
- features dependem de EEG multicanal COG-BCI, não sendo diretamente
  equivalentes a um headset TGAM de canal único;
- não há indicação de uso clínico ou de segurança crítica.

## 8. Próximos passos recomendados

1. Avaliar em participantes adicionais nunca usados para escolha de modelo ou
   limiar.
2. Criar features temporais, como média e tendência das últimas janelas, para
   capturar a evolução da fadiga em vez de uma única janela de oito segundos.
3. Ajustar o limiar conforme o cenário: reduzir o limiar aumenta sensibilidade;
   elevá-lo reduz alertas falsos.
4. Se forem usados dados sintéticos, aplicá-los apenas como augmentation do
   treino e medir o resultado exclusivamente em participantes reais isolados.

## 9. Reprodutibilidade

O notebook `data/train_cog_bci_binary.ipynb` reconstrói as features, compara os
modelos e exporta `models/vigilance_model.joblib`. A suíte atual de testes pode
ser executada com:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Na última verificação, todos os 30 testes passaram.
