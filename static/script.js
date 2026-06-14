/*
 * static/script.js
 * Lógica da SPA: envia a consulta ao backend e renderiza a comparação entre
 * Word2Vec e Transformers, além da resposta final e das imagens.
 */

// Elementos da página
const form = document.getElementById("form-busca");
const campo = document.getElementById("campo-consulta");
const status = document.getElementById("status");

const painelInterpretacao = document.getElementById("painel-interpretacao");
const infoTokens = document.getElementById("info-tokens");
const infoIntencaoFinal = document.getElementById("info-intencao-final");
const infoMetodoFinal = document.getElementById("info-metodo-final");
const resposta = document.getElementById("resposta");

const painelComparacao = document.getElementById("painel-comparacao");
// Word2Vec
const w2vIntencao = document.getElementById("w2v-intencao");
const w2vSimilaridade = document.getElementById("w2v-similaridade");
const w2vTempo = document.getElementById("w2v-tempo");
const w2vDim = document.getElementById("w2v-dim");
const w2vEmbedding = document.getElementById("w2v-embedding");
// Transformer
const trIntencao = document.getElementById("tr-intencao");
const trSimilaridade = document.getElementById("tr-similaridade");
const trTempo = document.getElementById("tr-tempo");
const trDim = document.getElementById("tr-dim");
const trEmbedding = document.getElementById("tr-embedding");
const trIndisponivel = document.getElementById("tr-indisponivel");

const painelImagens = document.getElementById("painel-imagens");
const contadorImagens = document.getElementById("contador-imagens");
const gradeImagens = document.getElementById("grade-imagens");

// Lightbox (imagem ampliada)
const modal = document.getElementById("modal");
const modalImg = document.getElementById("modal-img");
const modalLegenda = document.getElementById("modal-legenda");
const modalFechar = document.getElementById("modal-fechar");

// Eventos
form.addEventListener("submit", (e) => {
    e.preventDefault();
    const consulta = campo.value.trim();
    if (consulta) pesquisar(consulta);
});
document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        campo.value = chip.textContent;
        pesquisar(chip.textContent);
    });
});

// Fecha o lightbox: botão "×", clique fora da imagem ou tecla Esc.
modalFechar.addEventListener("click", fecharModal);
modal.addEventListener("click", (e) => { if (e.target === modal) fecharModal(); });
document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !modal.hidden) fecharModal();
});

// Envia a consulta ao backend
async function pesquisar(consulta) {
    mostrarStatus("Processando consulta nas duas abordagens...", false);
    painelInterpretacao.hidden = true;
    painelComparacao.hidden = true;
    painelImagens.hidden = true;

    try {
        const resp = await fetch("/buscar", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ consulta }),
        });
        const dados = await resp.json();

        if (!resp.ok) {
            mostrarStatus(dados.erro || "Erro ao processar a consulta.", true);
            return;
        }
        esconderStatus();
        renderizar(dados);
    } catch (erro) {
        mostrarStatus("Falha de conexão com o servidor.", true);
        console.error(erro);
    }
}

// Renderiza todo o resultado
function renderizar(dados) {
    // Interpretação / resposta final
    infoTokens.textContent = "[" + dados.tokens.join(", ") + "]";
    infoIntencaoFinal.textContent =
        dados.intencao_final_rotulo + " (" + dados.intencao_final + ")";
    infoMetodoFinal.textContent = dados.metodo_final;
    resposta.textContent = dados.resposta;
    painelInterpretacao.hidden = false;

    // Comparação — Word2Vec
    const w = dados.word2vec;
    w2vIntencao.textContent = w.intencao;
    w2vSimilaridade.textContent = (w.similaridade * 100).toFixed(1) + "%";
    w2vTempo.textContent = w.tempo_ms + " ms";
    w2vDim.textContent = w.embedding_dim;
    w2vEmbedding.textContent = "[" + w.embedding_amostra.join(", ") + "]";

    // Comparação — Transformer
    const t = dados.transformer;
    if (t.disponivel) {
        trIndisponivel.hidden = true;
        trIntencao.textContent = t.intencao;
        trSimilaridade.textContent = (t.similaridade * 100).toFixed(1) + "%";
        trTempo.textContent = t.tempo_ms + " ms";
        trDim.textContent = t.embedding_dim;
        trEmbedding.textContent = "[" + t.embedding_amostra.join(", ") + "]";
    } else {
        trIntencao.textContent = "—";
        trSimilaridade.textContent = "—";
        trTempo.textContent = "—";
        trDim.textContent = "—";
        trEmbedding.textContent = "—";
        trIndisponivel.hidden = false;
        trIndisponivel.textContent =
            "Transformer indisponível: " + (t.erro || "modelo não carregado") +
            ". A resposta usou Word2Vec.";
    }
    painelComparacao.hidden = false;

    // Imagens
    gradeImagens.innerHTML = "";
    contadorImagens.textContent = dados.imagens.length;
    if (dados.imagens.length > 0) {
        dados.imagens.forEach((img) => gradeImagens.appendChild(criarCard(img)));
        painelImagens.hidden = false;
    } else {
        painelImagens.hidden = true;
    }
}

// Card de uma imagem
function criarCard(img) {
    const card = document.createElement("div");
    card.className = "card";
    const src = "/" + img.caminho_imagem; // ex.: /images/agua1.png
    card.innerHTML =
        '<img src="' + src + '" alt="Imagem ' + img.id + '" loading="lazy">' +
        '<div class="meta">' +
            '<span class="categoria">' + formatarCategoria(img.categoria) + "</span>" +
            '<div class="linha-meta">' +
                "<span>" + img.data_imagem + "</span>" +
                '<span class="badge">' + img.origem + "</span>" +
            "</div>" +
            '<div class="linha-meta"><span>ID #' + img.id + "</span></div>" +
        "</div>";
    // Clicar no card abre a imagem ampliada no lightbox.
    card.addEventListener("click", () => abrirModal(img));
    return card;
}

function formatarCategoria(c) { return c.replace(/_/g, " "); }

// ---------- Lightbox ----------
function abrirModal(img) {
    modalImg.src = "/" + img.caminho_imagem;
    modalImg.alt = "Imagem " + img.id + " - " + img.categoria;
    modalLegenda.textContent =
        formatarCategoria(img.categoria) + " · " + img.data_imagem +
        " · " + img.origem + " · ID #" + img.id;
    modal.hidden = false;
    document.body.style.overflow = "hidden"; // trava o scroll do fundo
}

function fecharModal() {
    modal.hidden = true;
    modalImg.src = "";
    document.body.style.overflow = "";
}

// Status helpers
function mostrarStatus(msg, erro) {
    status.textContent = msg;
    status.classList.toggle("erro", !!erro);
    status.hidden = false;
}
function esconderStatus() { status.hidden = true; }
