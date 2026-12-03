# xai-narrativas-rag

Módulo que gera **explicações em linguagem natural** para gráficos **SHAP** e **LIME** de
modelos preditivos clínicos, usando um **LLM** com **geração aumentada por recuperação (RAG)**.

Faz parte do Trabalho de Conclusão de Curso *Explicação de gráficos SHAP e LIME em linguagem
natural com LLM e geração aumentada por recuperação no apoio à decisão clínica*, de Anderson
Morbeck Pires (Ciência da Computação, Universidade Estadual de Santa Cruz, 2026). O módulo foi
desenvolvido e testado junto ao MediDec, ferramenta de apoio à decisão clínica em UTI, mas o
núcleo é genérico: qualquer aplicação que exiba gráficos SHAP ou LIME pode usá-lo pela API.

## Como funciona

O módulo é um serviço independente, acessado por uma API REST. A aplicação envia o gráfico em
uma de duas formas, e o módulo devolve um texto curto que interpreta o gráfico para um
profissional de saúde.

| Via | Entrada | Papel |
|---|---|---|
| Principal (`json`) | Os números que geraram o gráfico (contrato JSON) | Fonte das explicações |
| Experimental (`imagem`) | A imagem do gráfico (PNG/JPEG) | Comparação: mede a perda de fidelidade quando só a imagem está disponível |

Na via de imagem, um LLM multimodal primeiro extrai os valores do gráfico para o mesmo formato
JSON, e a partir daí as duas vias seguem o mesmo fluxo, orquestrado com **LangGraph**:

```
validar → [extrair da imagem] → recuperar (RAG) → montar prompt → gerar → verificar
                                                        ↑                     │
                                                        └──── reprovado ──────┘
```

- **Recuperação (RAG):** combina a busca exata da definição de cada variável, documentos sempre
  incluídos (salvaguardas) e uma busca por similaridade textual com TF-IDF, sem modelos de
  *embedding*.
- **Prompt:** um *guard prompt* com regras de segurança (a saída é uma predição estatística,
  nunca um diagnóstico; não inventar valores; não ler pesos do LIME como contribuições aditivas,
  entre outras).
- **Verificação:** regras determinísticas, checadas por código: o texto deve citar a variável
  de maior impacto, ficar dentro do limite de palavras, usar apenas parágrafos corridos e
  terminar com a ressalva de que não substitui o julgamento clínico. Um texto reprovado volta à
  montagem do prompt, com até duas novas tentativas.

Gráficos suportados: SHAP *Waterfall*, LIME, importância global SHAP e SHAP *Summary*
(*beeswarm*).

## Instalação

Requer Python 3.11 ou superior.

```bash
git clone https://github.com/beckmorr/xai-narrativas-rag.git
cd xai-narrativas-rag
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.exemplo .env    # escolha o provedor de LLM e coloque a chave de API
```

## Uso

```bash
.venv/bin/uvicorn app.main:app --port 8005
```

A documentação interativa da API fica em <http://localhost:8005/docs>.

### Rotas

| Método | Rota | O que faz |
|---|---|---|
| `POST` | `/api/explicar/` | Gera a explicação (`pipeline`: `json` ou `imagem`) |
| `POST` | `/api/referencia/` | Extrai a leitura correta (gabarito) do gráfico a partir do JSON |
| `POST` | `/api/renderizar/` | Desenha o gráfico (PNG em base64) a partir do JSON |
| `GET` | `/api/llm/` | Lista os LLMs do catálogo `llms.json` e a disponibilidade de cada um |
| `GET` | `/api/dominios/` | Lista os domínios da base de conhecimento |
| `GET` | `/api/health/` | Verifica se o serviço está no ar |

### Exemplo de pedido

```bash
curl -X POST http://localhost:8005/api/explicar/ \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline": "json",
    "tipo_grafico": "shap_waterfall",
    "dominio": "exemplo",
    "modelo": {
      "nome": "Mortalidade em UTI",
      "classe_positiva": "Óbito",
      "classe_negativa": "Sobrevida",
      "classe_positiva_desfavoravel": true,
      "threshold": 0.12
    },
    "grafico": {
      "metodo": "shap",
      "escala": "log_odds",
      "valor_base": -1.662,
      "contribuicoes": [
        {"variavel": "nPropDiasVM", "contribuicao": 1.30, "valor": 1},
        {"variavel": "cFaixaEtaria", "contribuicao": -0.96, "valor": 1},
        {"variavel": "nPropDiasTempCorpElevada", "contribuicao": 0.22, "valor": 0.714}
      ]
    }
  }'
```

Os valores acima são fictícios. Na via `imagem`, envie `imagem_base64` no lugar de `grafico`.
Para domínios sem pasta própria na base de conhecimento, o glossário pode ir no próprio pedido,
no campo `descricoes_variaveis`.

## Configuração

Toda a configuração fica no `.env` (veja os comentários em `.env.exemplo`):

- **LLM de texto e LLM multimodal:** provedor e modelo de cada via. Há suporte a Anthropic,
  OpenAI, Google Gemini, Groq, OpenRouter, Ollama (local) e qualquer servidor compatível com a
  API da OpenAI.
- **Parâmetros do fluxo:** temperatura, número de novas tentativas, limite de palavras,
  quantidade de documentos recuperados por similaridade.

O arquivo `llms.json` define o catálogo de modelos exibido no seletor da interface e pode ser
editado livremente. Para verificar se um modelo lê imagens:

```bash
.venv/bin/python ferramentas/testar_llm_visao.py --provedor <provedor>
```

## Estrutura

```
app/                  código do serviço
  main.py             API (FastAPI)
  contrato.py         formato genérico de pedido e resposta
  grafo.py            fluxo de geração (LangGraph)
  conhecimento.py     base de conhecimento e índice TF-IDF
  recuperacao.py      estratégias de recuperação (exata, fixa e por similaridade)
  prompts.py          guard prompt e templates
  llm.py              cliente dos provedores de LLM
  catalogo.py         leitura do llms.json e disponibilidade dos modelos
  extracao.py         extração dos valores a partir da imagem (via experimental)
  verificacao.py      regras determinísticas de verificação da resposta
  referencia.py       leitura correta do gráfico (gabarito da avaliação)
  metricas.py         métricas de fidelidade (Jaccard, τ de Kendall, erro absoluto)
  renderizacao.py     desenho dos gráficos a partir do JSON
conhecimento/
  geral/              métodos SHAP e LIME, guias de leitura dos gráficos e salvaguardas
  dominios/exemplo/   domínio fictício que mostra o formato (usado nos testes)
ferramentas/          geração dos casos de teste e da base do domínio a partir do MediDec
avaliacao/            scripts do protocolo de inspeção (execução, codificação cega, análise
                      das notas e LLM como juiz)
docs/fonte/           scripts que geram o guia do serviço em PDF
tests/                testes automatizados, sem acesso à rede (LLM simulado)
```

### Novo domínio

Para usar o módulo com outra ferramenta, crie uma pasta em `conhecimento/dominios/<nome>/` com
um `glossario.json` (nome e definição de cada variável) e um `modelos.json` (o que cada modelo
prevê, classes e limiar), seguindo o formato da pasta `exemplo`, e envie `"dominio": "<nome>"`
no pedido.

O domínio do MediDec, usado no TCC, não está no repositório. Quem tiver acesso ao MediDec pode
recriá-lo a partir dos metadados dos modelos com `ferramentas/gerar_conhecimento_medidec.py`.

## Testes

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

## Dados e ética

Os casos de teste e o material da avaliação foram gerados a partir de bases derivadas do
**MIMIC-IV**, cujo termo de uso não permite a redistribuição dos dados. Por isso, este
repositório contém apenas o código e a base de conhecimento. Para reproduzir a avaliação, é
preciso ter credenciamento no PhysioNet e acesso às bases do MediDec (veja a seção 3.2.7 do
TCC).

Ao usar o módulo com dados reais de pacientes, envie as requisições apenas a provedores que não
retenham os dados nem os usem para treinamento, ou use modelos locais (Ollama). As explicações
geradas são interpretações estatísticas do modelo preditivo e não substituem o julgamento
clínico.

## Licença

Distribuído sob a licença MIT. Veja o arquivo [LICENSE](LICENSE).

## Como citar

> PIRES, Anderson Morbeck. **Explicação de gráficos SHAP e LIME em linguagem natural com LLM e
> geração aumentada por recuperação no apoio à decisão clínica**. 2026. Trabalho de Conclusão de
> Curso (Bacharelado em Ciência da Computação) – Universidade Estadual de Santa Cruz, Ilhéus,
> 2026.
