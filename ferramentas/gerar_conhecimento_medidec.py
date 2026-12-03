"""Gera a base de conhecimento do domínio MediDec (glossário clínico + contexto dos modelos).

O narrative-service é genérico: tudo o que é específico de uma ferramenta fica em
conhecimento/dominios/<nome>/. Este script monta o domínio "medidec" a partir dos
metadados que o próprio MediDec já mantém (schemas das variáveis, regras clínicas e FAQ
dos modelos), para que o glossário acompanhe os modelos sem ser reescrito à mão.

Uso (a partir da pasta narrative-service):
    .venv/bin/python ferramentas/gerar_conhecimento_medidec.py \
        --prediction-service ../prediction_service
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
FONTE_MORT = "Metadados do modelo de mortalidade no MediDec (schema das variáveis e codificação, metadata.json)."
SAIDA = RAIZ / "conhecimento" / "dominios" / "medidec"

# Variáveis do EVM que não têm equivalente no modelo de mortalidade.
EVM_MANUAIS = {
    "nDiaInicioEpisodioVM": (
        "Dia de início do episódio de ventilação mecânica",
        "Dia de internação na UTI em que começou o episódio atual de ventilação mecânica invasiva "
        "(1 = primeiro dia de internação). Valores maiores indicam que o paciente foi intubado mais "
        "tardiamente na internação.",
    ),
    "nFRUltimo": (
        "Frequência respiratória (FR), último valor",
        "Último registro de frequência respiratória durante a ventilação mecânica, em incursões "
        "respiratórias por minuto (irpm). FR elevada no suporte ventilatório pode indicar maior "
        "esforço respiratório. Valor ausente significa que não houve registro.",
    ),
    "nPSVUltimo": (
        "Pressão de suporte (PSV), último valor",
        "Último registro de pressão de suporte ventilatório, em cmH2O. Pressões de suporte mais "
        "baixas costumam acompanhar pacientes mais próximos do desmame. Valor ausente significa "
        "que não houve registro de modo PSV.",
    ),
    "nFiO2Ultimo": (
        "Fração inspirada de oxigênio (FiO2), último valor",
        "Último registro da fração inspirada de oxigênio ofertada pelo ventilador, em porcentagem "
        "(21% corresponde ao ar ambiente). FiO2 mais alta indica maior necessidade de oxigênio.",
    ),
    "nPEEPUltimo": (
        "PEEP, último valor",
        "Último registro da pressão positiva expiratória final (PEEP), em cmH2O. PEEP mais alta "
        "costuma indicar maior necessidade de suporte para manter a oxigenação.",
    ),
    "nHCO3Ultimo": (
        "Bicarbonato (HCO3), último valor",
        "Último registro de bicarbonato sérico na gasometria, em mEq/L (referência aproximada de "
        "22 a 26 mEq/L). Valores baixos sugerem acidose metabólica; valores altos podem refletir "
        "alcalose metabólica ou compensação de retenção de CO2.",
    ),
    "nPropDiasBHPositivoVM": (
        "Proporção de dias com balanço hídrico positivo ou zero durante a VM",
        "Proporção dos dias do episódio de ventilação mecânica com balanço hídrico diário maior "
        "ou igual a zero (entrada de líquidos maior ou igual à saída).",
    ),
    "nPropDiasMagnesioHipoVM": (
        "Proporção de dias com magnésio baixo durante a VM",
        "Proporção dos dias do episódio de ventilação mecânica com magnésio sérico abaixo de "
        "1,6 mg/dL.",
    ),
    "nPropDiasNora025MaisVM": (
        "Proporção de dias com noradrenalina acima de 0,25 mcg/kg/min durante a VM",
        "Proporção dos dias do episódio de ventilação mecânica em que a taxa máxima de "
        "noradrenalina foi maior que 0,25 mcg/kg/min, indicando necessidade de suporte "
        "vasopressor em dose moderada a alta.",
    ),
}

# Prefixo de cada grupo de variáveis, usado só para enriquecer o texto do glossário.
NOTAS_PREFIXO = {
    "nProp": "É uma proporção entre 0 e 1 (0 = nenhum dia, 1 = todos os dias da janela observada).",
    "cFreq": "É uma variável categórica ordinal; os códigos estão descritos abaixo.",
    "nMedia": "É uma média diária ao longo da janela observada.",
}


def _nota_prefixo(var_id: str) -> str:
    for prefixo, nota in NOTAS_PREFIXO.items():
        if var_id.startswith(prefixo):
            return " " + nota
    return ""


def _codigos_dos_campos(campos_modelo: list[dict]) -> dict[str, dict[str, str]]:
    codigos = {}
    for campo in campos_modelo:
        cod = campo.get("codificacao")
        if cod:
            codigos[campo["id"]] = {str(c["valor"]): str(c["descricao"]) for c in cod}
    return codigos


def _texto_codigos(codigos: dict[str, str] | None) -> str:
    if not codigos:
        return ""
    partes = [f"{k} = {v}" for k, v in codigos.items()]
    return " Códigos: " + "; ".join(partes) + "."


def gerar(ps: Path) -> None:
    aux = ps / "files" / "auxiliary_files"
    modelos_dir = ps / "files" / "prediction_models"
    schema_mort = json.loads((aux / "mortalidade_feature_schema.json").read_text())
    meta_mort = json.loads((modelos_dir / "mortalidade" / "metadata.json").read_text())
    meta_evm = json.loads((modelos_dir / "evm" / "metadata.json").read_text())

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evm_features",
        ps / "sprc-transform" / "src" / "sprc_transform" / "modules" / "evm" / "features.py",
    )
    # features.py importa o pacote sprc_transform; lemos só o dicionário ALIASES pelo texto.
    texto_features = Path(spec.origin).read_text()
    inicio = texto_features.index("ALIASES = {")
    fim = texto_features.index("}", inicio) + 1
    aliases_evm: dict[str, str] = eval(texto_features[inicio + len("ALIASES = "):fim])  # noqa: S307

    cod_mort = _codigos_dos_campos(meta_mort["campos_modelo"])
    id_mort = meta_mort["idModelo"]
    id_evm = meta_evm["idModelo"]

    docs: dict[str, dict] = {}

    # --- Modelo de mortalidade ------------------------------------------------
    for var_id, info in schema_mort.items():
        titulo = info.get("descricao") or var_id
        codigos = cod_mort.get(var_id) or info.get("rotulos")
        texto = f"{var_id}: {titulo}.{_nota_prefixo(var_id)}{_texto_codigos(codigos)}"
        docs[var_id] = {
            "id": var_id,
            "tipo": "variavel",
            "titulo": titulo,
            "fonte": FONTE_MORT,
            "texto": texto,
            "codigos": codigos or {},
            "modelos": [id_mort],
        }

    # --- Modelo de extubação (EVM) -------------------------------------------
    campos_evm = [c["id"] for c in meta_evm["campos_modelo"]]
    for var_id in campos_evm:
        if var_id in docs:  # variáveis compartilhadas (sexo, faixa etária, IMC)
            docs[var_id]["modelos"].append(id_evm)
            continue
        if var_id in EVM_MANUAIS:
            titulo, definicao = EVM_MANUAIS[var_id]
            codigos = None
            fonte = "Definição redigida pelo autor a partir dos campos do modelo de extubação do MediDec."
        elif var_id in aliases_evm and aliases_evm[var_id] in schema_mort:
            origem = aliases_evm[var_id]
            base = schema_mort[origem].get("descricao") or origem
            titulo = f"{base} (durante a ventilação mecânica)"
            definicao = (
                f"Mesma definição de {origem} ({base}), mas calculada apenas sobre os dias do "
                "episódio de ventilação mecânica que antecedem a avaliação de extubação."
            )
            codigos = cod_mort.get(origem) or schema_mort[origem].get("rotulos")
            fonte = FONTE_MORT + " Adaptada ao episódio de ventilação mecânica do modelo de extubação."
        else:
            raise SystemExit(f"Sem definição para a variável do EVM {var_id}")
        texto = f"{var_id}: {titulo}. {definicao}{_nota_prefixo(var_id)}{_texto_codigos(codigos)}"
        docs[var_id] = {
            "id": var_id,
            "tipo": "variavel",
            "titulo": titulo,
            "fonte": fonte,
            "texto": texto,
            "codigos": codigos or {},
            "modelos": [id_evm],
        }

    # --- Contexto dos modelos ----------------------------------------------
    def contexto(meta: dict, polaridade: str) -> dict:
        faq = meta["faq"][0]["perguntas"]
        resumo = " ".join(" ".join(q["resposta"]) for q in faq[:2])
        return {
            "id": f"modelo:{meta['idModelo']}",
            "tipo": "modelo",
            "titulo": f"Contexto do modelo preditivo {meta['nomeModelo']} ({meta['idModelo']})",
            "fonte": "Metadados do modelo no MediDec (metadata.json): classes, limiar operacional e FAQ de uso assistencial.",
            "texto": (
                f"Modelo {meta['nomeModelo']} do MediDec: classificador XGBoost explicado com "
                f"SHAP TreeExplainer (contribuições em log-odds). Classe 1 = {meta['classes']['1']}; "
                f"classe 0 = {meta['classes']['0']}. Limiar operacional: "
                f"{meta['threshold_operacional']:.2f}. {polaridade} {resumo}"
            ),
        }

    modelos = [
        contexto(
            meta_mort,
            "A classe positiva (óbito) é desfavorável: contribuição SHAP positiva aumenta o risco "
            "de óbito previsto, e contribuição negativa o reduz.",
        ),
        contexto(
            meta_evm,
            "A classe positiva (sucesso na extubação) é favorável: contribuição SHAP positiva "
            "aumenta a probabilidade prevista de sucesso (reduz o risco de insucesso), e "
            "contribuição negativa reduz a probabilidade de sucesso.",
        ),
    ]

    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "glossario.json").write_text(
        json.dumps(list(docs.values()), ensure_ascii=False, indent=2) + "\n"
    )
    (SAIDA / "modelos.json").write_text(json.dumps(modelos, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(docs)} variáveis e {len(modelos)} modelos gravados em {SAIDA}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-service", type=Path, default=RAIZ.parent / "prediction_service")
    gerar(parser.parse_args().prediction_service)
