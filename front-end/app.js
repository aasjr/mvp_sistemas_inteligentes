// Comunicação REST e navegação SPA.
const $ = id => document.getElementById(id);

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok) {
    const detalhes = Object.values(data.errors?.json || {}).flat().join(" ");
    throw new Error(detalhes || data.message || data.erro || "Falha na API.");
  }
  return data;
}

function mostrarErro(error) {
  $("erro").textContent = error.message;
}

async function carregarModelos() {
  const select = $("modelo");
  select.disabled = true;
  $("enviar").disabled = true;
  try {
    const modelos = await api("/api/modelos");
    select.replaceChildren();
    for (const modelo of modelos) {
      const option = new Option(modelo.nome, modelo.id);
      select.add(option);
    }
    if (!modelos.length) {
      select.add(new Option("Nenhum modelo encontrado", ""));
      return;
    }
    if (modelos.some(m => m.id === "modelo_cart")) select.value = "modelo_cart";
    select.disabled = false;
    $("enviar").disabled = false;
  } catch (error) {
    mostrarErro(error);
  }
}

function criarLinha(a) {
  const tr = document.createElement("tr");
  const valores = [
    a.id, new Date(a.criado_em).toLocaleString("pt-BR"), a.modelo,
    a.Age, a.SystolicBP, a.DiastolicBP, a.BS.toLocaleString("pt-BR", {maximumFractionDigits: 2}),
    a.BodyTemp.toLocaleString("pt-BR", {maximumFractionDigits: 2}), a.HeartRate,
    a.classe, a.risco
  ];
  for (const valor of valores) {
    const td = document.createElement("td");
    td.textContent = valor;
    tr.append(td);
  }
  const td = document.createElement("td");
  const botao = document.createElement("button");
  botao.textContent = "Excluir";
  botao.className = "delete";
  botao.addEventListener("click", async () => {
    if (!confirm("Excluir análise #" + a.id + "?")) return;
    botao.disabled = true;
    try {
      await api("/api/analises/" + a.id, { method: "DELETE" });
      await carregarHistorico();
    } catch (error) {
      mostrarErro(error);
      botao.disabled = false;
    }
  });
  td.append(botao);
  tr.append(td);
  return tr;
}

async function carregarHistorico() {
  $("erro").textContent = "";
  $("count").textContent = "Carregando...";
  try {
    const dados = await api("/api/analises");
    $("count").textContent = dados.length + " análise(s)";
    $("rows").replaceChildren(...dados.map(criarLinha));
  } catch (error) {
    $("count").textContent = "Não foi possível carregar o histórico.";
    mostrarErro(error);
  }
}

function navegar() {
  const historico = location.hash === "#historico";
  $("nova").hidden = historico;
  $("historico").hidden = !historico;
  $("erro").textContent = "";
  document.querySelectorAll("nav a").forEach(a => {
    const ativo = a.hash === (historico ? "#historico" : "#nova");
    a.classList.toggle("active", ativo);
    if (ativo) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (historico) carregarHistorico();
  else carregarModelos();
}

$("form").addEventListener("submit", async event => {
  event.preventDefault();
  $("erro").textContent = "";
  $("resultado").hidden = true;
  $("enviar").disabled = true;
  try {
    const dados = Object.fromEntries(new FormData(event.target));
    for (const campo of ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]) {
      dados[campo] = Number(dados[campo]);
    }
    const a = await api("/api/analises", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(dados)
    });
    $("resultado").textContent = [
      "Análise #" + a.id + " salva.",
      "Modelo: " + a.modelo,
      "Classe prevista: " + a.classe,
      "Classificação do modelo: " + a.risco
    ].join("\n");
    $("resultado").hidden = false;
  } catch (error) {
    mostrarErro(error);
  } finally {
    $("enviar").disabled = false;
  }
});

$("refresh").addEventListener("click", carregarHistorico);
window.addEventListener("hashchange", navegar);
navegar();
