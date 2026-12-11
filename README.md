# Benchmark de Biometria Comportamental: Dinâmica de Digitação (_Keystroke Dynamics_)

## 1. Objetivo e Hipóteses do Projeto

Este trabalho realiza uma **avaliação comparativa profunda** entre diferentes paradigmas de Aprendizado de Máquina aplicados à **autenticação biométrica contínua/comportamental (1:1)**.

### O Problema do Mundo Real

Em sistemas tradicionais de autenticação, se um invasor descobre a senha de um usuário, ele obtém acesso imediato. A dinâmica de digitação adiciona uma **segunda camada invisível de segurança**, verificando se o _ritmo neuromuscular_ (milissegundos entre pressionar e soltar teclas) corresponde ao padrão histórico do legítimo dono da conta.

### O que Estamos Tentando Provar (Perguntas de Pesquisa)

1. **Eficácia por Paradigma:** Algoritmos complexos (como Redes Neurais e Árvores de Isolamento) superam métodos estatísticos leves (como Distância de Manhattan) em cenários com poucas amostras por usuário?
2. **Impacto da Usabilidade (Tamanho do Cadastro):** Qual é a perda de segurança (aumento da taxa de erro) quando reduzimos o treinamento inicial de **200 digitações** (cenário ideal) para **50 digitações** (cenário realista para um usuário final)?
3. **Seleção de Atributos (Custo vs. Benefício):** É possível manter uma autenticação segura utilizando apenas o tempo de retenção da tecla (_Hold Time_ - 11 atributos), descartando os tempos de transição entre teclas (_Flight Time_ - 20 atributos)?

---

## 2. O Dataset (_CMU Keystroke Dynamics Benchmark_)

Utiliza-se a base oficial _DSL-StrongPasswordData_ (Killourhy & Maxion, Carnegie Mellon University), padrão-ouro na literatura da área.

- **Página oficial:** <https://www.cs.cmu.edu/~keystroke/>
- **Download direto do CSV:** <https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv>
- **Artigo de referência:** K. S. Killourhy e R. A. Maxion, "Comparing Anomaly-Detection Algorithms for Keystroke Dynamics", *DSN 2009*. <https://doi.org/10.1109/DSN.2009.5270346>
- Uma cópia do arquivo (`DSL-StrongPasswordData.csv`) já está na raiz deste repositório, então não é preciso baixá-lo. Para obter a versão oficial:

  ```bash
  curl -O https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv
  ```

- **Volume:** 20.400 amostras coletadas de **51 voluntários** (`s002` a `s057`).
- **Coleta:** Todos os participantes digitaram exatamente a mesma senha forte (`.tie5Roanl` + `Enter`) **400 vezes**, divididas em **8 sessões de 50 repetições** em dias distintos (capturando variações naturais de fadiga e ritmo).
- **Atributos (31 features temporais em segundos):**
  - **`H.` (_Hold Time_ - 11 colunas):** Tempo em que a tecla permanece pressionada (_KeyDown_ → _KeyUp_).
  - **`DD.` (_Down-Down Time_ - 10 colunas):** Intervalo entre pressionar uma tecla e pressionar a próxima.
  - **`UD.` (_Up-Down Time / Flight Time_ - 10 colunas):** Intervalo entre soltar uma tecla e pressionar a próxima.

---

## 3. Metodologia Experimental

Para simular um sistema real de verificação **1:1 (Dono vs. Impostor)** sem vazamento de dados (_data leakage_), o pipeline executa os seguintes passos para cada um dos 51 usuários:

1. **Isolamento do Alvo:** Um usuário é definido como "dono da conta" e os outros 50 atuam como impostores que conhecem a senha.
2. **Divisão Temporal:**
   - **Treino:** Primeiras amostras do dono (200 ou 50, dependendo do cenário). _Nenhum dado de impostor é visto no treino (detecção de anomalias de uma classe)._
   - **Teste Genuíno:** Últimas 200 amostras do próprio dono (coletadas em sessões posteriores).
   - **Teste de Impostor:** 5 amostras de cada um dos outros 50 usuários (**250 tentativas de invasão**).
3. **Normalização Estrita:** O `StandardScaler` é ajustado exclusivamente no conjunto de treino do dono e aplicado nos dados de teste.
4. **Modelos Avaliados:**
   - **Distância de Manhattan Escalada:** Baseline estatístico baseado na distância absoluta até o vetor médio do usuário.
   - **One-Class SVM (RBF):** Fronteira não-linear ao redor do comportamento legítimo.
   - **Isolation Forest:** Conjunto de árvores que isola padrões atípicos.
   - **Autoencoder (MLPRegressor):** Rede neural treinada para reconstruir o padrão do dono; tentativas de impostores geram alto erro de reconstrução.
5. **Métricas Biométricas:**
   - **FAR (_False Acceptance Rate_):** Impostores aceitos indevidamente.
   - **FRR (_False Rejection Rate_):** Usuários legítimos bloqueados.
   - **EER (_Equal Error Rate_):** Ponto de equilíbrio onde FAR = FRR (quanto menor, melhor).
   - **Latência (ms):** Tempo médio de inferência por tentativa de login.

---

## 4. Como Reproduzir

### Requisitos

- Python 3.13 e o gerenciador de pacotes [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Opcional, só para compilar o relatório: uma distribuição LaTeX com `latexmk` (TeX Live ou MacTeX).

### Passo a passo

```bash
git clone https://github.com/WilsonCazarre/keystroke-dynamics-benchmark.git
cd keystroke-dynamics-benchmark
uv sync                        # cria o ambiente e instala as dependências
uv run python main.py          # roda os 3 cenários e salva os CSVs em resultados/ (~15 s)
uv run python estatisticas.py  # testes de Wilcoxon, IC por bootstrap e TOST
uv run python graficos.py      # gera as figuras em latex/figuras/ (300 DPI)
cd latex && latexmk -pdf relatorio.tex   # compila o relatório em PDF
```

Os EERs são determinísticos (sementes fixas). A latência depende da máquina.

### Estrutura do repositório

| Arquivo | Conteúdo |
|---|---|
| `main.py` | experimento: carrega a base, treina os 4 detectores por usuário e calcula EER, curva DET e latência |
| `estatisticas.py` | testes de Wilcoxon pareados, IC 95% por bootstrap e teste de equivalência (TOST, margem ±1 p.p.) |
| `graficos.py` | figuras do relatório |
| `DSL-StrongPasswordData.csv` | base de dados da CMU (ver seção 2) |
| `resultados/tabela_consolidada.csv` | EER médio, desvio padrão e latência por cenário e modelo |
| `resultados/eer_por_usuario.csv` | EER e latência de cada um dos 51 usuários |
| `resultados/det_media.csv` | curva DET média (FRR média por FAR) |
| `resultados/wilcoxon.csv` | testes de Wilcoxon entre modelos e entre cenários |
| `resultados/equivalencia.csv` | IC por bootstrap e TOST |
| `latex/relatorio.tex` / `latex/relatorio.pdf` | relatório final (Resumo, Introdução, Revisão da Literatura, Metodologia, Experimentos e Conclusões) |
| `latex/figuras/` | figuras usadas no relatório |
