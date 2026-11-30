# Etapa 6: Pré-treino geral e ajuste fino com Machado

Diário técnico da etapa 6. Cada seção explica o conceito, depois o que foi feito, o
resultado medido e a lição. As decisões formais estão em
[DECISOES.md](../DECISOES.md).

**Objetivo da etapa:** pré-treinar (pretraining) o modelo num corpus geral em
português, sem Machado, ajustá-lo (fine-tuning) com o treino de Machado e comparar
com o modelo "só Machado" da etapa 5, na mesma validação (validation).

**Estado:** concluída. O pré-treino melhorou a validação de Machado em 4,5% em bits
por byte e reduziu o sobreajuste (overfitting) a 40% do que era (seção 9).

---

## 1. Por que pré-treinar

A etapa 5 terminou num limite de **dados**, não de modelo. O médio (12 milhões de
parâmetros (parameters)) já decorava o treino: 0,85 nats de distância entre
validação e treino, validação parada nos últimos 1.000 passos, e só 2% melhor que
o pequeno com o triplo de parâmetros. Com 2,25 milhões de tokens, 5.000 passos dão
36 voltas (epochs) pelo mesmo texto.

Boa parte do que o modelo precisa aprender não é "Machado", é **português**: que
"que" vem antes de verbo, como se concorda o adjetivo, onde vai a vírgula. Isso se
aprende com qualquer texto. A ideia do pré-treino é:

1. **Pré-treino:** aprender português num corpus grande e variado, sem Machado.
2. **Ajuste fino:** continuar o treino, com os mesmos pesos (weights), só no treino
   de Machado, para aprender o estilo dele.

É o que os modelos grandes fazem, em escala muito maior. A pergunta desta etapa é
se, nesta escala pequena, isso já melhora a validação de Machado.

---

## 2. A fonte: Wikisource em português

O Wikisource é a biblioteca de textos da Wikimedia: obras em domínio público ou de
licença livre, transcritas por voluntários. Usamos o **dump** (cópia completa do
site) de 2026-11-01, fixado pela data e conferido pelo SHA-1 que a Wikimedia
publica: rodar de novo dá o mesmo corpus.

Há dois tipos de página com texto:

- **Obras digitadas** (espaço principal): o texto está na própria página.
- **Livros escaneados** (espaço "Página:"): cada página do livro é transcrita à
  parte, ao lado da imagem. A página da obra só as inclui (transclusão). Para ter o
  livro, juntamos as páginas na ordem do número.

### Wikitexto para texto

As páginas estão em wikitexto, a marcação do MediaWiki (`{{c|CAPÍTULO III}}`,
`[[Autor:Fulano|Fulano]]`, `<ref>nota</ref>`). Usamos a biblioteca
`mwparserfromhell` só para analisar a marcação em árvore (parse tree). O que fazer
com cada nó está escrito à mão em
[`wikisource.py`](../../src/machado_gpt/wikisource.py):

- modelos (templates) de formatação mantêm o texto (`{{c|CAPÍTULO III}}` vira
  "CAPÍTULO III");
- navegação, tabelas, notas (`<ref>`), cabeçalhos de página e caixas de licença
  saem;
- a palavra hifenizada na virada de página (`{{hífen|aper|aperfeiçoamento}}` no fim
  de uma, o resto no começo da outra) aparece uma vez só, inteira;
- como no MediaWiki, uma quebra de linha simples é um espaço e uma linha em branco
  separa parágrafos; poemas (`<poem>`) mantêm os versos.

### Qualidade das páginas escaneadas

Cada página escaneada tem um nível de revisão. Ficamos só com as **revisadas ao
menos uma vez** (níveis 3 e 4):

| nível | significado | palavras |
|---|---|---|
| 0 | sem texto | 4.315 |
| 1 | OCR bruto, não revisado | 8.638.700 (descartadas) |
| 2 | marcada como problemática | 48.204 (descartadas) |
| 3 | revisada | 7.932.438 |
| 4 | validada por uma segunda pessoa | 1.215.828 |

O nível 1 é quase metade dos escaneados. Ensinar o modelo com erros de OCR
("rn" no lugar de "m", palavras cortadas) seria ensinar português errado.

---

## 3. Tirar Machado do pré-treino (regra, com testes)

Se o pré-treino lesse a validação ou o teste de Machado, a comparação com a etapa 5
seria trapaça: o modelo já teria visto as respostas. Também o tiramos do **treino**
de Machado, para que ele só entre no ajuste fino e a separação entre as duas fases
fique limpa.

Dois filtros:

1. **Por autor:** sai o documento cujo cabeçalho (ou o índice do livro escaneado)
   tem Machado de Assis como autor. Foram 1.175 documentos, 1,24 milhão de
   palavras.
2. **Por texto:** Machado também aparece sem o nome, citado em antologias, em
   jornais, em documentos sem cabeçalho. Sai todo parágrafo que tenha **2 ou mais
   sequências de 8 palavras** em comum com o corpus de Machado.

### Grafia antiga

O corpus de Machado da etapa 1 está em grafia modernizada; muitas edições do
Wikisource estão na original ("ella", "hontem", "theatro", "commercio", "Braz").
Uma comparação literal não acharia nada. Antes de comparar, cada palavra é
normalizada: minúsculas, sem acentos, ph→f, th→t, y→i, z→s, letras dobradas
simples, h mudo fora (mantendo ch, lh, nh). Assim, "Ella sahiu hontem do theatro"
e "Ela saiu ontem do teatro" viram a mesma sequência.

### Por que 2 sequências, e não 1

Uma sequência de 8 palavras sozinha pode ser frase feita, que qualquer autor
escreve ("cada um puxa a brasa para sua sardinha", "da Lei de 28 de setembro de
1871"). Duas sequências em comum já indicam o mesmo trecho.

### O vazamento de *O Almada*

Depois de gerar o corpus, conferimos o resultado em vez de confiar no filtro:
procuramos no corpus geral todas as sequências de 8 palavras da validação e do
teste de Machado.

Apareceu *O Almada*, poema de Machado que está na **validação**, inteiro, cerca de
1.850 palavras no treino do pré-treino. Estava num documento sem autor no
cabeçalho, com **um verso por parágrafo**:

```
A Preguiça, no entanto, conduzira

Aos macios colchões o grande Almada,

E um sono amigo lhe fechara os olhos,
```

O filtro contava as sequências **dentro** de cada parágrafo. Um verso tem 8 a 10
palavras, então tem no máximo 2 ou 3 sequências próprias, e quase nunca 2 em comum.
Cada verso escapava sozinho.

**Correção:** as sequências passam a correr pelo documento inteiro, atravessando os
parágrafos, e cada sequência em comum conta para todo parágrafo que ela toca. Uma
frase feita no meio de outro texto continua tocando 1 sequência só. Versos seguidos
de um poema de Machado formam muitas sequências, e todos saem. Um teste de
regressão reproduz o caso com versos de 5 palavras.

| | parágrafos removidos por texto | palavras |
|---|---|---|
| filtro por parágrafo | 271 | 31.385 |
| filtro pelo documento | 634 | 33.849 |

Na nova conferência, nenhum parágrafo toca 2 ou mais sequências da validação ou do
teste. Restam 25 sequências isoladas, todas frases feitas, nomes próprios ou
citações curtas.

### Lições

- **Um filtro é uma hipótese sobre os dados.** "Um trecho de Machado tem 2
  sequências no mesmo parágrafo" era verdade para prosa e falso para verso. Só a
  conferência do resultado mostrou isso.
- **Conferir no resultado, não no código.** Os testes do filtro passavam; o
  vazamento só apareceu quando procuramos a validação dentro do corpus gerado.
- **Um caso achado vira teste.** O teste de regressão garante que uma mudança
  futura não volte ao filtro antigo.

---

## 4. Validação geral

Separamos ~1% dos documentos, pelo SHA-256 do título (o mesmo método da divisão por
obra da etapa 1), como **validação geral**. Ela serve só para acompanhar o
pré-treino: saber se o modelo está aprendendo português ou decorando o Wikisource.
A medida que importa no fim continua sendo a validação de Machado da etapa 5.

---

## 5. O corpus geral

Código: [`build_general.py`](../../src/machado_gpt/build_general.py). Resultado em
[`results/06-wikisource.json`](../../results/06-wikisource.json).

| | |
|---|---|
| documentos | 24.623 |
| palavras | 26,7 milhões (26,2 M treino, 0,47 M validação geral) |
| digitadas / escaneadas | 17,8 M / 8,9 M palavras |
| em relação ao treino de Machado (1,3 M palavras) | ~20× |

Os autores com mais texto, depois dos documentos sem autor no cabeçalho (4,8 M
palavras) e das coletâneas ("Vários"), são Eça de
Queirós, Monteiro Lobato, Aluísio Azevedo, Joaquim Manuel de Macedo e Lima Barreto:
boa parte do século XIX, próximo da época de Machado.

---

## 6. Tokenização

O tokenizador é o **da etapa 4, sem mudança**, treinado só no treino de Machado.
Treinar um novo no corpus geral talvez comprimisse melhor, mas mudaria duas coisas
de uma vez em relação à etapa 5, e a comparação deixaria de dizer qual delas
ajudou.

Código: [`tokenize_general.py`](../../src/machado_gpt/tokenize_general.py).

| | tokens | bytes por token |
|---|---|---|
| treino geral | 53.316.135 | 3,01 |
| validação geral | 905.201 | 3,25 |
| treino de Machado (etapa 4) | 2.251.901 | 3,42 |

O texto geral comprime menos: o tokenizador aprendeu as junções (merges) com o
vocabulário de Machado, e o Wikisource tem grafia antiga, legislação e outros
assuntos. É o preço esperado de manter o tokenizador.

Com o lote (batch) da etapa 5 (64 × 256 = 16.384 tokens por passo), 5.000 passos
leem 82 milhões de tokens: **1,5 volta** pelo corpus geral, contra 36 pelo de
Machado. O modelo verá quase tudo uma vez só, e decorar fica bem mais difícil.

### Dois problemas achados no caminho

1. **Memória.** A primeira versão abria 21 processos e juntava os ids numa lista de
   inteiros Python (cerca de 28 bytes cada, contra 2 de um `uint16`), numa máquina
   com 3 GB livres. Foi a causa provável de o editor ter caído no meio da
   tokenização. A versão atual usa no máximo 6 processos, devolve `uint16` e
   confere a ida e volta (round trip) de cada documento no próprio processo. Pico
   de 1,4 GB; 1 minuto no total.
2. **Separador entre documentos.** Codificar documento por documento só dá os
   mesmos ids que codificar o texto inteiro se a pré-tokenização (pre-tokenization)
   cortar no mesmo lugar. No texto inteiro, `\n\n\nPalavra` vira `\n\n` + `\n` +
   `Palavra`: a regra de espaços deixa o último antes da palavra. Um pedaço que
   **termina** em `\n\n\n` vira um único `\n\n\n`. Pondo o separador no **começo**
   do documento seguinte, as duas formas coincidem. O teste que comparava as duas
   achou a diferença; a ida e volta exata, sozinha, não acharia, porque as duas
   formas decodificam no mesmo texto.

---

## 7. Arquivos e reprodução

```bash
uv run python -m machado_gpt.build_general     # baixa o dump (~1x), monta o corpus (~12 min)
uv run python -m machado_gpt.tokenize_general  # codifica (~1 min)
uv run pytest
```

- Corpus em `data/processed/general/` e tokens em `runs/06-general/`, fora do Git.
- Estatísticas, SHA-256 do tokenizador e dos `.bin` em
  `results/06-wikisource.json`, versionado.
- Testes: [`test_wikisource.py`](../../tests/test_wikisource.py),
  [`test_build_general.py`](../../tests/test_build_general.py),
  [`test_tokenize_general.py`](../../tests/test_tokenize_general.py).

---

## 8. Plano do treino (aprovado)

Uma variável muda em relação à etapa 5: o modelo começa pré-treinado. Modelo,
tokenizador, validação e medida (bits por byte) continuam os mesmos.

### Fase 1: pré-treino

- **Modelo:** o **médio** da etapa 5 (6 camadas (layers), C = 384, ~12 M de
  parâmetros). É o que mais sofreu com a falta de dados.
- **Dados:** o treino geral, 53,3 M de tokens.
- **Duração:** **1 volta**, 3.254 passos de 16.384 tokens. Cada trecho é visto uma
  vez só, então não há como decorar.
- **Uma volta de verdade.** Na etapa 5, cada lote (batch) sorteia janelas em
  posições aleatórias, **com reposição**. Sorteando tantas janelas quanto cabem no
  texto, cerca de 1/e (37%) do texto nunca é lido e outra parte é lida duas vezes.
  No Machado, com 36 voltas, isso não importava. Numa volta só, importa. O
  pré-treino corta o texto em janelas sem sobreposição, embaralha e serve cada uma
  uma vez (`WindowSampler`). O ajuste fino continua sorteando, como na etapa 5.
- **Dropout 0.** O dropout existe contra o sobreajuste (overfitting), que não
  acontece numa volta só. Desligá-lo deixa o modelo aprender mais por passo. É a
  prática dos pré-treinos de verdade. O dropout não tem pesos, então pode voltar a
  0,2 no ajuste fino sem mudar nada no modelo.
- **Taxa de aprendizado (learning rate):** a do médio na etapa 5, 6·10⁻⁴, com
  warmup de 200 passos e cosseno até 6·10⁻⁵.
- **O que acompanhar:**
  - a validação geral, que diz se o modelo está aprendendo português;
  - a **validação de Machado**, só como curva. Ela mostra quanto o modelo "sabe de
    Machado" sem nunca tê-lo lido.
- **Escolha:** o `best.pt` do pré-treino é o de menor perda na validação **geral**
  (numa volta só, na prática é o do fim). A validação de Machado não decide nada
  nesta fase.

### Fase 2: ajuste fino (fine-tuning)

- **Partida:** os pesos do fim do pré-treino, com um otimizador (AdamW) novo.
- **Dados:** o treino de Machado, o mesmo da etapa 5.
- **Taxa de aprendizado menor, 2·10⁻⁴** (um terço da do pré-treino), com warmup de
  100 passos e cosseno até 2·10⁻⁵. Uma taxa grande desmancharia o que o pré-treino
  ensinou; o modelo só precisa se ajustar.
- **Dropout 0,2**, como na etapa 5: agora o texto se repete e o sobreajuste volta.
- **Até 3.000 passos**, com parada antecipada (early stopping) pela validação de
  Machado (10 avaliações sem melhora), como na etapa 5. O teste é reportado uma vez.

### A comparação

| | validação | teste | distância validação − treino |
|---|---|---|---|
| etapa 5, médio só Machado | 1,663 bpb | 1,632 bpb | 0,85 nats |
| pré-treinado, antes do ajuste | ? | | |
| pré-treinado + ajuste fino | ? | ? | ? |

Mais as amostras (samples) com os mesmos começos da etapa 5 ("Capitu", "Não
consultes dicionários."). Se o ganho for claro, a mesma receita pode ser repetida no
pequeno, para ver se a vantagem do tamanho reaparece quando há dados.

### Custo e ambiente

- **Colab gratuito, T4,** como na etapa 5. Tempo estimado: cerca de 13 min de
  pré-treino e até 12 min de ajuste fino.
- **Dados regenerados no Colab,** conferidos pelos SHA-256 de
  `results/06-wikisource.json` e `results/04-bpe.json`: o dump tem 88 MB, e montar e
  tokenizar o corpus leva cerca de 20 min.
- **Checkpoints** no Drive do proprietário, como na etapa 5.

### Código

- **Treino:** `train()` da etapa 5 ganha dois parâmetros opcionais: pesos de
  partida e conjuntos extras para avaliar. Sem eles, o comportamento é o de antes,
  e os testes da etapa 5 continuam valendo.
- **Script novo** `train_general.py`, com `--phase pretrain` e `--phase finetune`.
  Ele confere os dados pelos SHA-256 e grava `results/06-*.json`.
- **Testes:**
  - o ajuste fino parte exatamente dos pesos do pré-treino;
  - o pré-treino recusa dados que não batem com os SHA-256;
  - retomar dá o mesmo resultado que não parar.
- **Notebook** `notebooks/06-colab.ipynb`, versionado sem saídas (outputs).

---

## 9. Resultados

Os dois treinos rodaram na T4 do Colab, com o código do commit `d43f5e7`. Os dados
regenerados lá saíram idênticos aos locais (catálogo, tokenizador e os cinco
conjuntos, pelos SHA-256). O pré-treino levou 14 min (3.254 passos) e o ajuste fino,
14 min (3.000 passos).

### A comparação

Validação e teste de Machado, os mesmos da etapa 5:

| modelo | validação | teste | distância validação − treino |
|---|---|---|---|
| etapa 5: médio, só Machado | 1,663 bpb (3,872 nats) | 1,632 bpb | 0,85 nats |
| pré-treinado, **sem nunca ver Machado** | 1,628 bpb (3,791 nats) | | |
| pré-treinado + ajuste fino | **1,588 bpb** (3,697 nats) | **1,569 bpb** | **0,34 nats** |

- **O ganho:** 4,5% na validação (de 1,663 para 1,588 bits por byte) e 3,9% no teste.
  Para comparar, o médio da etapa 5 ganhava só 2% do pequeno com o triplo de
  parâmetros.
- **O sobreajuste caiu a 40%:** a distância entre validação e treino foi de 0,85
  para 0,34 nats. O modelo decora muito menos o treino de Machado.
- **Quase metade do ganho (47%) veio antes do ajuste fino.** O modelo que só leu o
  Wikisource já prevê Machado melhor (1,628) que o modelo treinado 36 voltas no
  próprio Machado (1,663). Na curva, a validação de Machado do pré-treino passa o
  melhor ponto da etapa 5 por volta do passo 2.400.

O resultado vem de uma execução só (uma semente (seed)). Não medimos a variação
entre execuções.

### O que as curvas mostram

**Pré-treino.** As três perdas caem juntas até o fim, sem platô. A validação geral
ainda caía 0,005 nats nos últimos 54 passos, então mais texto, ou uma segunda volta,
provavelmente ainda ajudaria. A validação de Machado acompanha a geral de perto,
cerca de 0,29 nats acima. Aprender português em geral é, em boa parte, aprender
Machado.

**Ajuste fino.**

- **O começo piora.** A validação de Machado sobe de 3,791 para 3,860 nos primeiros
  100 passos e só volta ao ponto de partida por volta do passo 800. Duas causas
  prováveis, não testadas separadamente:
  - o otimizador AdamW novo começa sem as médias dos gradientes, então os primeiros
    passos são mal calibrados;
  - o dropout passa de 0 para 0,2, e o modelo, treinado sem ele, precisa se
    readaptar.
- **No fim, ainda melhorando.** O melhor ponto foi o último passo (3.000), e a
  validação ainda caía, devagar (0,001 nats a cada 100 passos). A parada antecipada
  (early stopping) não chegou a agir. Quem limitou foi o cosseno, que levou a taxa
  de aprendizado (learning rate) ao mínimo.
- **O modelo esquece o português geral.** A validação geral sobe de 3,503 para 4,057
  nats (de 1,557 para 1,803 bits por byte), quase toda nos primeiros 1.000 passos.
  Ele troca o português do Wikisource pelo de Machado. É o "esquecimento
  catastrófico" (catastrophic forgetting) em escala pequena. Para este projeto não
  importa, porque o que conta é a validação de Machado.

### As amostras

Com o mesmo começo e a mesma semente da etapa 5 (os primeiros 200 símbolos gerados):

- **Pré-treinado, antes do ajuste**, a partir de "Capitu": "Capitulo Propências
  Pública das Respeitas Junta são Companhas - John Werens: Wrkere está nos
  elevadores da Formação Companhian Geral…". É o tom do Wikisource: documentos
  oficiais, nomes estrangeiros, vocabulário técnico.
- **Depois do ajuste fino**, a partir de "Capitu": "Capitu piedoso, convidou o nosso
  Rubião o seu amigo o que lhe disse do correspondente; agora passou a dissipar-se
  que era outro. A baronesa vira todas as horas em que se preparara apaixonado;
  depois, saíra da sala." Volta o mundo de Machado: Rubião, Iaiá, José Dias, a
  baronesa, o mais-que-perfeito ("vira", "preparara", "saíra").
- **Etapa 5, só Machado**, a partir de "Capitu": "Capitu piedosa, em que, se esta
  palavra sacudia a pica, inclinava-se a pontilha, mas não deixou nada."

As amostras não medem nada: são uma ilustração, não uma métrica. A sintaxe do modelo
ajustado parece um pouco mais longa e encadeada, mas essa é uma impressão de leitura.
A medida é a da tabela.

### Lições

- **O limite era de dados, e mais dados resolveram.** O mesmo modelo, com a mesma
  validação, melhorou sem nenhuma mudança de arquitetura. É a razão de os LLMs serem
  pré-treinados em quantidades enormes de texto geral.
- **Texto "de outro autor" ensina o autor.** Sem ver uma linha de Machado, o modelo
  aprendeu o bastante de português para superar o modelo especializado.
- **O ajuste fino é uma troca.** O modelo ganha Machado e perde o português geral. Se
  o objetivo fosse um modelo geral que também escreve como Machado, seria preciso
  misturar os dois corpora no ajuste fino, ou usar uma taxa de aprendizado menor.
- **O começo do ajuste fino é frágil.** Aquecer o otimizador por mais passos, ou
  manter o dropout igual nas duas fases, são os primeiros testes se quisermos tirar
  mais do ajuste fino.

### Checkpoints

No Drive do proprietário, com os SHA-256 registrados em `results/`:

- pré-treino `best.pt`: `29794eac5348…` (`results/06-pretrain-medium.json`);
- ajuste fino `best.pt`: `4c4ff379b6b3…` (`results/06-finetune-medium.json`). O
  ajuste fino registra que partiu exatamente do checkpoint do pré-treino
  (`init_sha256`).

## 10. A mesma receita no modelo pequeno

**A pergunta.** Na etapa 5, o médio (12,3 M de parâmetros (parameters)) era só 2%
melhor que o pequeno (4,3 M), com o triplo do tamanho. A suspeita era falta de dados:
com 1,3 milhão de símbolos, a capacidade extra servia para decorar. Se for isso, com o
pré-treino a vantagem do médio deveria crescer.

**Como.** A mesma receita, mudando só o tamanho: pré-treino de 1 volta com dropout 0 e
taxa de aprendizado (learning rate) 10⁻³ (a do pequeno na etapa 5), e ajuste fino com
um terço dela, dropout 0,2 e parada antecipada pela validação de Machado. Os dados
conferiram pelos SHA-256, idênticos aos do médio. O pré-treino levou 6 min e o ajuste
fino, 6 min, na T4.

### Um tropeço: a paciência

Na primeira rodada, o ajuste fino do pequeno parou no passo 1.000 e não melhorou nada.

- **O começo do ajuste fino piora nos dois tamanhos** (seção 9): a validação de
  Machado do pequeno subiu de 3,914 para 4,050 nats nos primeiros 100 passos.
- **A parada antecipada compara com o passo 0.** Com paciência (patience) 10, ela
  desiste depois de 10 avaliações seguidas sem superar o melhor ponto. O médio voltou
  abaixo do passo 0 na 8ª avaliação, por pouco. O pequeno, na 10ª, ainda estava em
  3,942, caindo, e o melhor checkpoint ficou sendo o próprio modelo pré-treinado.
- **A correção:** paciência 30 para os dois tamanhos. O médio nunca passou 10
  avaliações sem melhorar e foi até o passo 3.000, então com paciência 30 o resultado
  dele é idêntico; um teste confere isso no resultado registrado. Só o ajuste fino do
  pequeno foi refeito, a partir do mesmo checkpoint do pré-treino.

A regra mudou depois de ver um resultado. Está registrado em
[DECISOES.md](../DECISOES.md), com os números da rodada descartada.

### O resultado

Validação e teste de Machado, em bits por byte:

| modelo | pequeno (4,3 M) | médio (12,3 M) | vantagem do médio |
|---|---|---|---|
| etapa 5: só Machado | 1,696 | 1,663 | 2,0% |
| etapa 6: só pré-treino, sem ver Machado | 1,681 | 1,628 | 3,2% |
| etapa 6: pré-treino + ajuste fino | **1,657** | **1,588** | **4,2%** |
| teste, pré-treino + ajuste fino | 1,636 | 1,569 | 4,1% |

- **A vantagem do tamanho dobrou**, de 2,0% para 4,2%. Com mais dados, o médio
  aproveita a capacidade que antes sobrava.
- **O pequeno ganha menos com os mesmos dados:** 2,3% sobre a etapa 5, contra 4,5% do
  médio. No pré-treino sozinho, 0,9% contra 2,1%.
- **O pequeno com pré-treino empata com o médio sem pré-treino** (1,657 contra
  1,663): neste caso, dados valeram tanto quanto triplicar o modelo.
- **Menos sobreajuste nos dois.** A distância entre validação e treino no fim do
  ajuste fino foi 0,27 nats no pequeno e 0,34 no médio. Na etapa 5 era 0,85 no médio.
- **O pequeno esquece um pouco mais o português geral**: a validação geral foi de
  1,618 para 1,887 bits por byte (médio: de 1,557 para 1,803).
- **Ainda melhorando no fim.** Como no médio, o melhor ponto foi o último passo
  (3.000), e quem parou o treino foi o cosseno da taxa de aprendizado.

Cada número vem de uma execução só (uma semente (seed)). A diferença de 2% da etapa 5
pode estar dentro da variação entre execuções; a de 4,2% é mais segura, mas também
não foi medida com várias sementes.

### Lições

- **Tamanho e dados crescem juntos.** Um modelo maior só rende se houver texto para
  ocupar a capacidade. É a ideia das leis de escala (scaling laws), que guiam o
  tamanho dos LLMs atuais: para cada orçamento de computação, há uma proporção boa
  entre parâmetros e símbolos de treino.
- **Uma regra de parada pode decidir o resultado.** A paciência 10 parecia inofensiva
  no médio e anulou o ajuste fino do pequeno. Olhar a curva, e não só o número final,
  foi o que mostrou o problema.

### Checkpoints

No Drive do proprietário, com os SHA-256 registrados em `results/`:

- pré-treino `best.pt`: `0c8548a29476…` (`results/06-pretrain-small.json`);
- ajuste fino `best.pt`: `dc99eaf92aff…` (`results/06-finetune-small.json`), que
  registra o checkpoint de partida (`init_sha256`).

---

## Etapa 6: critérios de pronto (PRD)

- [x] Corpus geral em português com licença verificada (seção 2 e
  [DECISOES.md](../DECISOES.md)).
- [x] Comparação entre "só Machado" e "geral + Machado", na mesma validação e na
  mesma medida (seção 9).

---

## Próximos passos possíveis

O PRD termina nesta etapa. Se quisermos continuar, estes são os experimentos que os
resultados sugerem, todos escolhidos só pela validação. O teste já foi usado uma vez
para esta configuração.

1. ~~Repetir a receita no modelo pequeno~~: feito na seção 10. A vantagem do tamanho
   dobrou com os dados.
2. **Pré-treinar por mais tempo**: a validação geral ainda caía no fim da volta.
3. **Ajuste fino mais longo, ou com outra taxa**: a validação ainda caía no passo
   3.000, nos dois tamanhos.
4. **Várias sementes**: medir a variação entre execuções antes de confiar em
   diferenças de poucos por cento.
