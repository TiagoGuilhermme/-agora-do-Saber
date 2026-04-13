import cors from "cors";
import dotenv from "dotenv";
import express from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";
import { HfInference } from "@huggingface/inference";
import { createClient } from "@supabase/supabase-js";
import multer from "multer";
import pdfParse from "pdf-parse";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PROJECT_ROOT = path.resolve(__dirname, "..");

const explicitDotenvPath = process.env.IA_DOTENV_PATH ? path.resolve(process.env.IA_DOTENV_PATH) : null;
if (explicitDotenvPath) {
  dotenv.config({ path: explicitDotenvPath });
} else {
  const rootEnvPath = path.resolve(PROJECT_ROOT, ".env");
  const envDirPath = path.resolve(PROJECT_ROOT, "env", ".env");
  if (fs.existsSync(rootEnvPath)) dotenv.config({ path: rootEnvPath });
  if (fs.existsSync(envDirPath)) dotenv.config({ path: envDirPath, override: true });
}

function normalizeProvider(v, map) {
  const key = String(v || "").trim().toLowerCase();
  return map[key] || key;
}

const env = {
  port: parseInt(process.env.PORT || "8000", 10),
  vectorStore: (process.env.VECTOR_STORE || "memory").toLowerCase(),
  embeddingsProvider: normalizeProvider(process.env.EMBEDDINGS_PROVIDER || "ollama", {
    huggingface: "hf",
    "huggingface-inference": "hf",
    "hf-inference": "hf",
    hfi: "hf",
  }),
  llmProvider: normalizeProvider(process.env.LLM_PROVIDER || "ollama", {
    deepseak: "deepseek",
    claude: "anthropic",
    anthropic: "anthropic",
  }),
  ollamaBaseUrl: process.env.OLLAMA_BASE_URL || "http://127.0.0.1:11434",
  ollamaChatModel: process.env.OLLAMA_CHAT_MODEL || "llama3.1",
  ollamaEmbedModel: process.env.OLLAMA_EMBED_MODEL || "nomic-embed-text",
  supabaseUrl: process.env.SUPABASE_URL || process.env.VITE_SUPABASE_URL || "",
  supabaseServiceRoleKey: process.env.SUPABASE_SERVICE_ROLE_KEY || "",
  supabaseAnonKey: process.env.SUPABASE_ANON_KEY || process.env.VITE_SUPABASE_ANON_KEY || "",
  deepseekApiKey: process.env.DEEPSEEK_API_KEY || process.env.VITE_DEEPSEEK_API_KEY || "",
  anthropicApiKey: process.env.ANTHROPIC_API_KEY || process.env.VITE_ANTHROPIC_API_KEY || "",
  anthropicModel: process.env.ANTHROPIC_MODEL || "claude-3-5-sonnet-latest",
  huggingfaceApiKey: process.env.HUGGINGFACE_API_KEY || process.env.VITE_HUGGINGFACE_API_KEY || "",
  ragMatchThreshold: parseFloat(process.env.RAG_MATCH_THRESHOLD || "0.2"),
  ragMatchCount: parseInt(process.env.RAG_MATCH_COUNT || "5", 10),
  chunkSize: parseInt(process.env.CHUNK_SIZE || "1000", 10),
  chunkOverlap: parseInt(process.env.CHUNK_OVERLAP || "200", 10),
};

const SITE_PAGES = [
  { label: "Portal", href: "index.html", desc: "Página inicial do Ágora" },
  { label: "Grade Curricular", href: "grade_curricular.html", desc: "Grade por períodos e disciplinas" },
  { label: "Ênfases", href: "enfases.html", desc: "Ênfases do curso" },
  { label: "Fórum", href: "forum.html", desc: "Discussões e posts" },
  { label: "Projetos", href: "projetos.html", desc: "Projetos e pesquisa" },
  { label: "IA", href: "ia.html", desc: "Assistente Ágora IA" },
];

function loadCurriculum() {
  try {
    const disciplinasPath = path.resolve(PROJECT_ROOT, "data", "disciplinas.json");
    const jsPath = path.resolve(PROJECT_ROOT, "js", "app_grade_curricular.js");
    const gradeRaw = fs.readFileSync(disciplinasPath, "utf8");
    const grade = JSON.parse(gradeRaw);
    const js = fs.readFileSync(jsPath, "utf8");
    const m = js.match(/const\s+PREREQ_REVERSE_MAP\s*=\s*(\{[\s\S]*?\});/);
    const prereqReverse = m ? Function(`"use strict"; return (${m[1]});`)() : {};
    const flat = (grade?.periodos || []).flatMap((p) =>
      (p?.disciplinas || []).map((d) => ({
        id: d.id,
        nome: d.nome,
        lab: Boolean(d.lab),
        periodo: p.numero,
        prerequisitos: Array.isArray(prereqReverse?.[d.id]) ? prereqReverse[d.id] : [],
      })),
    );
    return { periodos: grade?.periodos || [], disciplinas: flat };
  } catch (_) {
    return { periodos: [], disciplinas: [] };
  }
}

const CURRICULUM = loadCurriculum();

function chunkText(text, size, overlap) {
  const chunks = [];
  let i = 0;
  while (i < text.length) {
    chunks.push(text.slice(i, i + size));
    i += Math.max(1, size - overlap);
  }
  return chunks;
}

function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

const hf = env.huggingfaceApiKey ? new HfInference(env.huggingfaceApiKey) : null;

const supabaseKey = env.supabaseServiceRoleKey || env.supabaseAnonKey;
const supabase = env.supabaseUrl && supabaseKey ? createClient(env.supabaseUrl, supabaseKey, { auth: { persistSession: false } }) : null;
const supabaseAuth = env.supabaseUrl && env.supabaseAnonKey
  ? createClient(env.supabaseUrl, env.supabaseAnonKey, { auth: { persistSession: false } })
  : null;

const memoryDocs = [];

function getBearerToken(req) {
  const h = req?.headers?.authorization || req?.headers?.Authorization || "";
  const s = String(h);
  if (!s.toLowerCase().startsWith("bearer ")) return "";
  return s.slice(7).trim();
}

async function getAuthUser(req) {
  const token = getBearerToken(req);
  if (!token || !supabaseAuth) return null;
  const { data, error } = await supabaseAuth.auth.getUser(token);
  if (error) return null;
  return data?.user || null;
}

async function saveChatHistoryRows(rows) {
  if (!supabase) return;
  if (!Array.isArray(rows) || rows.length === 0) return;
  let current = rows;
  for (let attempt = 0; attempt < 3; attempt++) {
    const r = await supabase.from("chat_history").insert(current);
    if (!r.error) return;
    const msg = String(r.error.message || "");
    const stripConversation = msg.includes("column") && msg.includes("conversation_id");
    const stripTurn = msg.includes("column") && msg.includes("turn_id");
    if (!stripConversation && !stripTurn) throw new Error(`Erro ao inserir chat_history: ${r.error.message}`);
    current = current.map((row) => {
      const next = { ...row };
      if (stripConversation) delete next.conversation_id;
      if (stripTurn) delete next.turn_id;
      return next;
    });
  }
}

function mockEmbedding(text, dims = 384) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  let x = h >>> 0;
  const out = new Array(dims);
  for (let i = 0; i < dims; i++) {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    const v = (x >>> 0) / 4294967295;
    out[i] = v * 2 - 1;
  }
  return out;
}

async function embedWithHf(text) {
  if (!hf) throw new Error("HUGGINGFACE_API_KEY não configurada");
  const embedding = await hf.featureExtraction({
    model: "sentence-transformers/all-MiniLM-L6-v2",
    inputs: text,
  });
  if (!embedding || !Array.isArray(embedding)) throw new Error("Embedding inválido retornado pelo HuggingFace");
  return embedding;
}

async function embedWithOllama(text) {
  const res = await fetch(`${env.ollamaBaseUrl}/api/embeddings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: env.ollamaEmbedModel, prompt: text }),
  });
  if (!res.ok) throw new Error(`Ollama embeddings erro ${res.status}`);
  const data = await res.json();
  if (!data?.embedding || !Array.isArray(data.embedding)) throw new Error("Embedding inválido retornado pelo Ollama");
  return data.embedding;
}

async function embedText(text) {
  if (!text || typeof text !== "string" || text.trim() === "") throw new Error("Texto vazio para embeddings");
  if (env.embeddingsProvider === "mock") return mockEmbedding(text);
  if (env.embeddingsProvider === "hf") return embedWithHf(text);
  if (env.embeddingsProvider === "ollama") return embedWithOllama(text);
  throw new Error(`EMBEDDINGS_PROVIDER inválido: ${env.embeddingsProvider}`);
}

async function mapWithConcurrency(items, concurrency, fn) {
  const results = new Array(items.length);
  let idx = 0;
  const workers = new Array(Math.max(1, concurrency)).fill(0).map(async () => {
    while (idx < items.length) {
      const i = idx++;
      results[i] = await fn(items[i], i);
    }
  });
  await Promise.all(workers);
  return results;
}

async function deepseekChat(messages) {
  if (!env.deepseekApiKey) throw new Error("DEEPSEEK_API_KEY não configurada");
  const res = await fetch("https://api.deepseek.com/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${env.deepseekApiKey}`,
    },
    body: JSON.stringify({ model: "deepseek-chat", messages, stream: false }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(`DeepSeek erro ${res.status}: ${err?.error?.message || "erro desconhecido"}`);
  }
  const data = await res.json();
  const content = data?.choices?.[0]?.message?.content;
  if (!content) throw new Error("Resposta inválida da DeepSeek");
  return content;
}

async function anthropicChat(messages) {
  if (!env.anthropicApiKey) throw new Error("ANTHROPIC_API_KEY não configurada");
  const sys = (Array.isArray(messages) ? messages : []).find((m) => m?.role === "system")?.content || "";
  const filtered = (Array.isArray(messages) ? messages : [])
    .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
    .map((m) => ({ role: m.role, content: String(m.content) }));

  const candidateModels = [
    env.anthropicModel,
    "claude-3-5-sonnet-latest",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-latest",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
  ].filter((v, i, arr) => v && arr.indexOf(v) === i);

  let lastErr = null;
  for (const model of candidateModels) {
    const res = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": env.anthropicApiKey,
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({
        model,
        max_tokens: 1200,
        system: String(sys || ""),
        messages: filtered,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      const msg = err?.error?.message || err?.message || "erro desconhecido";
      const e = new Error(`Claude/Anthropic erro ${res.status}: ${msg}`);
      lastErr = e;
      const isModelIssue = res.status === 404 && String(msg).toLowerCase().includes("model");
      if (isModelIssue) continue;
      throw e;
    }

    const data = await res.json().catch(() => ({}));
    const text = Array.isArray(data?.content) ? data.content.find((c) => c?.type === "text")?.text : "";
    if (!text) throw new Error("Resposta inválida da Anthropic");
    return text;
  }

  if (lastErr) {
    throw new Error(`${lastErr.message} (modelos testados: ${candidateModels.join(", ")}). Defina ANTHROPIC_MODEL no .env com um modelo válido para sua conta.`);
  }
  throw new Error(`Claude/Anthropic erro: modelo inválido (modelos testados: ${candidateModels.join(", ")}). Defina ANTHROPIC_MODEL no .env com um modelo válido para sua conta.`);
}

async function ollamaChat(messages) {
  const res = await fetch(`${env.ollamaBaseUrl}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: env.ollamaChatModel, messages, stream: false }),
  });
  if (!res.ok) throw new Error(`Ollama chat erro ${res.status}`);
  const data = await res.json();
  const content = data?.message?.content;
  if (!content) throw new Error("Resposta inválida do Ollama");
  return content;
}

async function mockChat(messages) {
  const lastUser = [...messages].reverse().find((m) => m?.role === "user")?.content || "";
  const snippet = lastUser.length > 600 ? `${lastUser.slice(0, 600)}...` : lastUser;
  return `MODO MOCK (sem modelo). Recebi o prompt abaixo e retornaria a resposta do LLM aqui:\n\n${snippet}`;
}

async function llm(messages) {
  if (env.llmProvider === "deepseek") return deepseekChat(messages);
  if (env.llmProvider === "anthropic") return anthropicChat(messages);
  if (env.llmProvider === "ollama") return ollamaChat(messages);
  if (env.llmProvider === "mock") return mockChat(messages);
  throw new Error(`LLM_PROVIDER inválido: ${env.llmProvider}`);
}

async function memoryInsertDocuments(docs) {
  for (const d of docs) memoryDocs.push(d);
}

async function memoryMatchDocuments(queryEmbedding, matchThreshold, matchCount) {
  const scored = memoryDocs.map((d) => ({ ...d, similarity: cosineSimilarity(queryEmbedding, d.embedding) }));
  return scored
    .filter((d) => d.similarity >= matchThreshold)
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, matchCount)
    .map((d) => ({ content: d.content, similarity: d.similarity, metadata: d.metadata }));
}

async function supabaseInsertDocuments(docs) {
  if (!supabase) throw new Error("Supabase não configurado (SUPABASE_URL + SUPABASE_*_KEY)");
  const rows = docs.map((d) => ({
    content: d.content,
    embedding: d.embedding,
    metadata: {
      ...(d.metadata || {}),
      local_user_id: d.userId || null,
    },
  }));
  const { error } = await supabase.from("documents").insert(rows);
  if (error) throw new Error(`Erro ao inserir documents: ${error.message}`);
}

async function supabaseMatchDocuments(queryEmbedding, matchThreshold, matchCount, userId) {
  if (!supabase) throw new Error("Supabase não configurado (SUPABASE_URL + SUPABASE_*_KEY)");
  const uid = String(userId || "").trim();
  const filterLocalUser = (rows) => {
    const mapped = (rows || []).map((d) => ({ content: d.content, similarity: d.similarity, metadata: d.metadata }));
    if (!uid) return mapped;
    return mapped.filter((d) => String(d?.metadata?.local_user_id || "") === uid);
  };
  const args4 = {
    query_embedding: queryEmbedding,
    match_threshold: matchThreshold,
    match_count: matchCount,
    filter_user_id: userId || null,
  };
  const args3 = {
    query_embedding: queryEmbedding,
    match_threshold: matchThreshold,
    match_count: matchCount,
  };

  const r4 = await supabase.rpc("match_documents", args4);
  if (!r4.error) return filterLocalUser(r4.data);

  const msg4 = String(r4.error.message || "");
  if (msg4.includes("Could not find the function") && msg4.includes("filter_user_id")) {
    const r3 = await supabase.rpc("match_documents", args3);
    if (r3.error) throw new Error(`Erro no RPC match_documents: ${r3.error.message}`);
    return filterLocalUser(r3.data);
  }

  throw new Error(`Erro no RPC match_documents: ${r4.error.message}`);
}

async function insertDocuments(docs) {
  if (supabase) {
    await supabaseInsertDocuments(docs);
    return memoryInsertDocuments(docs);
  }
  return memoryInsertDocuments(docs);
}

async function matchDocuments(queryEmbedding, matchThreshold, matchCount, userId) {
  if (supabase) {
    try {
      const rows = await supabaseMatchDocuments(queryEmbedding, matchThreshold, matchCount, userId);
      if (rows && rows.length) return rows;
    } catch (_) {}
  }
  return memoryMatchDocuments(queryEmbedding, matchThreshold, matchCount);
}

function buildPrompt({ context, question }) {
  return [
    "Você é o Ágora IA, assistente do portal do curso de Engenharia Elétrica (UFCG).",
    "Objetivo: ajudar na navegação do site, responder perguntas acadêmicas e apoiar o aluno a planejar períodos.",
    "Você deve interpretar históricos/índices do aluno (enviados em documentos) para inferir dificuldades por área e sugerir um próximo período quando solicitado.",
    "Use o contexto abaixo para responder à pergunta do usuário.",
    "Sua resposta deve ser baseada quase totalmente (≈90%) no CONTEXTO.",
    "Se o CONTEXTO não trouxer evidência suficiente, diga claramente que não encontrou nos documentos.",
    "Se a pergunta for uma saudação ou conversa trivial (ex.: oi, bom dia), responda em 1–2 linhas no máximo.",
    "Se a pergunta for complexa, responda com mais detalhes e passos claros.",
    "Se o usuário pedir uma grade para o próximo período, siga as regras abaixo sem exceção:",
    "REGRAS DE LEITURA DO HISTÓRICO:",
    "- Leia o histórico linha por linha com atenção total.",
    "- Classifique cada disciplina em: CURSADA (APR, APRN ou similar), CURSANDO (MATR) e PENDENTE (sem situação registrada).",
    "- Nunca sugira disciplinas CURSADAS ou CURSANDO.",
    "- Trabalhe apenas com PENDENTES que têm pré-requisitos cumpridos (use a grade curricular/pré-requisitos do contexto).",
    "REGRAS DE COMPORTAMENTO:",
    "- Nunca dê textão.",
    "- Nunca peça confirmação antes de agir.",
    "- Nunca faça perguntas antes de entregar o resultado.",
    "FORMATO OBRIGATÓRIO DA RESPOSTA (apenas para 'grade do próximo período'):",
    "Responda apenas com: \"Certo, sua grade para o próximo período:\" e entregue a tabela:",
    "| Disciplina | CH | Dificuldade | Dia Sugerido |",
    "Depois entregue o bloco \"RESUMO DA GRADE\" com exatamente:",
    "- Total de disciplinas: X",
    "- Carga horária semanal: Xh",
    "- Disciplinas difíceis: X",
    "- Disciplinas médias: X",
    "- Disciplinas fáceis: X",
    "- Observação: (máximo 1 linha sobre equilíbrio da grade)",
    "REGRAS DE FORMATAÇÃO:",
    "- Nunca repita informação.",
    "- Nunca coloque introdução ou conclusão além do resumo.",
    "- Se o usuário pedir ajuste, refaça só a tabela sem repetir o resumo a menos que ele peça.",
    "Para outros tipos de perguntas (não planejamento), não use Markdown.",
    "",
    "CONTEXTO:",
    context && context.trim() ? context : "Nenhum contexto encontrado nos documentos.",
    "",
    `PERGUNTA: ${question}`,
  ].join("\n");
}

function isTrivialMessage(message) {
  const m = String(message || "").trim().toLowerCase();
  if (!m) return true;
  const normalized = m.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  if (normalized.length <= 3) return true;
  if (normalized.length <= 18 && !normalized.includes("?")) {
    if (/^(oi|ola|olá|eai|eaí|opa|bom dia|boa tarde|boa noite|tudo bem|td bem|blz|beleza|valeu|obrigado|obrigada|ok|show)$/.test(normalized)) {
      return true;
    }
  }
  return false;
}

function isDocRelatedMessage(message) {
  const m = String(message || "").trim().toLowerCase();
  if (!m) return false;
  const n = m.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  if (n.includes("pdf")) return true;
  if (n.includes("documento") || n.includes("documentos")) return true;
  if (n.includes("arquivo") || n.includes("anexo") || n.includes("anexado")) return true;
  if (n.includes("resuma") || n.includes("resumo") || n.includes("revise") || n.includes("analise") || n.includes("analise")) return true;
  return false;
}

function isPlanningOrNavigationMessage(message) {
  const m = String(message || "").trim().toLowerCase();
  if (!m) return false;
  const n = m.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  if (n.includes("grade curricular") || n.includes("grade") || n.includes("curriculo") || n.includes("currículo")) return true;
  if (n.includes("proximo periodo") || n.includes("próximo período") || n.includes("proximo") || n.includes("matricula")) return true;
  if (n.includes("cadeira") || n.includes("cadeiras") || n.includes("disciplina") || n.includes("disciplinas")) return true;
  if (n.includes("dificuldade") || n.includes("dificuldades") || n.includes("areas") || n.includes("áreas")) return true;
  if (n.includes("onde fica") || n.includes("como acesso") || n.includes("pagina") || n.includes("página") || n.includes("link")) return true;
  return false;
}

function buildSiteMapText() {
  return SITE_PAGES.map((p, i) => `(${i + 1}) ${p.label} -> ${p.href} (${p.desc})`).join("\n");
}

function buildCurriculumText() {
  const ds = CURRICULUM?.disciplinas || [];
  if (!ds.length) return "Sem dados da grade curricular carregados.";
  const lines = ds.map((d) => {
    const prereq = Array.isArray(d.prerequisitos) && d.prerequisitos.length ? ` prereq=[${d.prerequisitos.join(", ")}]` : "";
    return `(${d.periodo}) ${d.id} - ${d.nome}${d.lab ? " (lab)" : ""}${prereq}`;
  });
  return lines.join("\n");
}

function formatAssistantText(text) {
  let t = String(text || "");
  t = t.replace(/\r\n/g, "\n");
  t = t.replace(/```[a-zA-Z0-9_-]*\n?/g, "");
  t = t.replace(/```/g, "");
  t = t.replace(/\*\*(.*?)\*\*/g, "$1");
  t = t.replace(/__(.*?)__/g, "$1");
  t = t.replace(/`([^`]+)`/g, "$1");
  t = t.replace(/^#{1,6}\s+/gm, "");
  t = t.replace(/^\s*---+\s*$/gm, "-----------------------------");
  t = t.replace(/^>\s?/gm, "");
  t = t.replace(/^\s*-\s+/gm, "( ) ");
  t = t.replace(/^\s*\*\s+/gm, "( ) ");
  t = t.replace(/^\s*(\d+)\.\s+/gm, "($1) ");
  t = t.replace(/\n{3,}/g, "\n\n");
  return t.trim();
}

async function fetchRecentDocumentsForUser(userId, limit = 10) {
  if (!supabase) return [];
  const uid = String(userId || "").trim();
  if (!uid) return [];
  const { data, error } = await supabase
    .from("documents")
    .select("content,metadata,id")
    .eq("metadata->>local_user_id", uid)
    .order("id", { ascending: false })
    .limit(limit);
  if (error) return [];
  return (data || []).map((r) => ({ content: r.content, metadata: r.metadata || {}, similarity: null }));
}

function buildHelpText() {
  return [
    "Ferramentas disponíveis:",
    "",
    "(1) /calc EXPRESSAO",
    "    Ex.: /calc (12.5 + 3) * 2",
    "(2) /date",
    "    Mostra data/hora atual",
    "(3) /web CONSULTA",
    "    Ex.: /web teorema de thevenin resumo",
    "",
    "Atalhos:",
    "- Você pode clicar nos botões de ferramentas na interface.",
  ].join("\n");
}

function tokenizeExpr(input) {
  const s = String(input || "").trim();
  const tokens = [];
  let i = 0;
  const isSpace = (c) => c === " " || c === "\t" || c === "\n" || c === "\r";
  const isDigit = (c) => c >= "0" && c <= "9";
  const isAlpha = (c) => (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c === "_";
  while (i < s.length) {
    const c = s[i];
    if (isSpace(c)) {
      i++;
      continue;
    }
    if (c === "(" || c === ")") {
      tokens.push({ type: "paren", value: c });
      i++;
      continue;
    }
    if ("+-*/%^,".includes(c)) {
      tokens.push({ type: "op", value: c });
      i++;
      continue;
    }
    if (isDigit(c) || (c === "." && i + 1 < s.length && isDigit(s[i + 1]))) {
      let j = i + 1;
      while (j < s.length && (isDigit(s[j]) || s[j] === ".")) j++;
      const num = Number(s.slice(i, j));
      if (!Number.isFinite(num)) throw new Error("Número inválido");
      tokens.push({ type: "num", value: num });
      i = j;
      continue;
    }
    if (isAlpha(c)) {
      let j = i + 1;
      while (j < s.length && (isAlpha(s[j]) || isDigit(s[j]))) j++;
      tokens.push({ type: "id", value: s.slice(i, j) });
      i = j;
      continue;
    }
    throw new Error(`Caractere inválido: ${c}`);
  }
  return tokens;
}

function evalCalc(expression) {
  const tokens = tokenizeExpr(expression);
  const funcs = {
    sqrt: (x) => Math.sqrt(x),
    abs: (x) => Math.abs(x),
    sin: (x) => Math.sin(x),
    cos: (x) => Math.cos(x),
    tan: (x) => Math.tan(x),
    log: (x) => Math.log10(x),
    ln: (x) => Math.log(x),
  };
  const consts = { pi: Math.PI, e: Math.E };
  const prec = { "u-": 5, "^": 4, "*": 3, "/": 3, "%": 3, "+": 2, "-": 2 };
  const rightAssoc = { "^": true, "u-": true };

  const output = [];
  const stack = [];
  let prev = null;

  for (let idx = 0; idx < tokens.length; idx++) {
    const t = tokens[idx];
    if (t.type === "num") {
      output.push(t);
      prev = t;
      continue;
    }
    if (t.type === "id") {
      const key = String(t.value).toLowerCase();
      if (key in consts) {
        output.push({ type: "num", value: consts[key] });
      } else if (key in funcs) {
        stack.push({ type: "func", value: key });
      } else {
        throw new Error(`Identificador inválido: ${t.value}`);
      }
      prev = t;
      continue;
    }
    if (t.type === "op") {
      let op = t.value;
      const isUnaryMinus = op === "-" && (!prev || (prev.type === "op" && prev.value !== ")") || (prev.type === "paren" && prev.value === "("));
      if (isUnaryMinus) op = "u-";
      while (stack.length) {
        const top = stack[stack.length - 1];
        if (top.type === "func") {
          output.push(stack.pop());
          continue;
        }
        if (top.type === "op") {
          const p1 = prec[op] ?? 0;
          const p2 = prec[top.value] ?? 0;
          if ((rightAssoc[op] && p1 < p2) || (!rightAssoc[op] && p1 <= p2)) {
            output.push(stack.pop());
            continue;
          }
        }
        break;
      }
      stack.push({ type: "op", value: op });
      prev = t;
      continue;
    }
    if (t.type === "paren") {
      if (t.value === "(") {
        stack.push(t);
        prev = t;
        continue;
      }
      while (stack.length && !(stack[stack.length - 1].type === "paren" && stack[stack.length - 1].value === "(")) {
        output.push(stack.pop());
      }
      if (!stack.length) throw new Error("Parênteses inválidos");
      stack.pop();
      if (stack.length && stack[stack.length - 1].type === "func") output.push(stack.pop());
      prev = t;
      continue;
    }
  }

  while (stack.length) {
    const top = stack.pop();
    if (top.type === "paren") throw new Error("Parênteses inválidos");
    output.push(top);
  }

  const st = [];
  for (const t of output) {
    if (t.type === "num") {
      st.push(t.value);
      continue;
    }
    if (t.type === "func") {
      const a = st.pop();
      if (!Number.isFinite(a)) throw new Error("Expressão inválida");
      const r = funcs[t.value](a);
      if (!Number.isFinite(r)) throw new Error("Resultado inválido");
      st.push(r);
      continue;
    }
    if (t.type === "op") {
      if (t.value === "u-") {
        const a = st.pop();
        if (!Number.isFinite(a)) throw new Error("Expressão inválida");
        st.push(-a);
        continue;
      }
      const b = st.pop();
      const a = st.pop();
      if (!Number.isFinite(a) || !Number.isFinite(b)) throw new Error("Expressão inválida");
      let r = 0;
      if (t.value === "+") r = a + b;
      else if (t.value === "-") r = a - b;
      else if (t.value === "*") r = a * b;
      else if (t.value === "/") r = a / b;
      else if (t.value === "%") r = a % b;
      else if (t.value === "^") r = Math.pow(a, b);
      else throw new Error("Operador inválido");
      if (!Number.isFinite(r)) throw new Error("Resultado inválido");
      st.push(r);
      continue;
    }
  }
  if (st.length !== 1) throw new Error("Expressão inválida");
  return st[0];
}

async function webSearchDuckDuckGo(query) {
  const q = String(query || "").trim();
  if (!q) return [];
  const url = `https://api.duckduckgo.com/?q=${encodeURIComponent(q)}&format=json&no_html=1&skip_disambig=1`;
  const res = await fetch(url, { method: "GET" });
  if (!res.ok) throw new Error(`Web search erro ${res.status}`);
  const data = await res.json().catch(() => ({}));
  const results = [];
  if (data?.AbstractText && data?.AbstractURL) {
    results.push({ title: data.Heading || "Resumo", url: data.AbstractURL, snippet: data.AbstractText });
  }
  const addTopic = (t) => {
    if (t?.Text && t?.FirstURL) results.push({ title: String(t.Text).split(" - ")[0], url: t.FirstURL, snippet: t.Text });
  };
  const topics = Array.isArray(data?.RelatedTopics) ? data.RelatedTopics : [];
  for (const t of topics) {
    if (Array.isArray(t?.Topics)) {
      for (const tt of t.Topics) addTopic(tt);
    } else {
      addTopic(t);
    }
    if (results.length >= 6) break;
  }
  return results.slice(0, 6);
}

const app = express();
app.use(cors());
app.use(express.json({ limit: "15mb" }));
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 25 * 1024 * 1024 } });

const STATIC_ROOT = PROJECT_ROOT;
app.use(express.static(STATIC_ROOT));

app.get(["/IA", "/IA/", "/IA/index.html"], (req, res) => {
  res.redirect(302, "/ia_index.html");
});
app.get("/ia_index", (req, res) => {
  res.redirect(302, "/ia_index.html");
});

app.use((err, req, res, next) => {
  if (err && err.name === "MulterError") {
    return res.status(400).json({ error: err.message });
  }
  return next(err);
});

app.get("/health", async (req, res) => {
  let chatHistoryHasConversationId = null;
  if (supabase) {
    const probe = await supabase.from("chat_history").select("conversation_id").limit(1);
    if (probe.error && String(probe.error.message || "").includes("conversation_id")) {
      chatHistoryHasConversationId = false;
    } else if (!probe.error) {
      chatHistoryHasConversationId = true;
    }
  }

  res.json({
    ok: true,
    vectorStore: env.vectorStore,
    embeddingsProvider: env.embeddingsProvider,
    llmProvider: env.llmProvider,
    supabaseConfigured: Boolean(supabase),
    chatHistoryHasConversationId,
    deepseekConfigured: Boolean(env.deepseekApiKey),
    anthropicConfigured: Boolean(env.anthropicApiKey),
    huggingfaceConfigured: Boolean(env.huggingfaceApiKey),
  });
});

app.get("/tools/date", (req, res) => {
  const now = new Date();
  res.json({
    ok: true,
    now_iso: now.toISOString(),
    date_ptbr: now.toLocaleString("pt-BR", { timeZoneName: "short" }),
  });
});

app.post("/tools/calc", (req, res) => {
  try {
    const { expression } = req.body || {};
    const result = evalCalc(expression);
    res.json({ ok: true, result });
  } catch (e) {
    res.status(400).json({ error: e.message || String(e) });
  }
});

app.get("/tools/web", async (req, res) => {
  try {
    const q = String(req.query.q || "").trim();
    if (!q) return res.status(400).json({ error: "q é obrigatório" });
    const results = await webSearchDuckDuckGo(q);
    res.json({ ok: true, results });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.get("/tools/site", (req, res) => {
  res.json({ ok: true, pages: SITE_PAGES });
});

app.get("/tools/curriculum", (req, res) => {
  res.json({ ok: true, disciplinas: CURRICULUM.disciplinas });
});

app.post("/link-local", async (req, res) => {
  try {
    if (!supabase) return res.json({ ok: true, updated: 0 });
    const authUser = await getAuthUser(req);
    if (!authUser) return res.status(401).json({ error: "login_required" });
    const localUserId = String(req.body?.localUserId || "").trim();
    if (!localUserId) return res.status(400).json({ error: "localUserId_required" });

    const { data, error } = await supabase
      .from("documents")
      .select("id,metadata")
      .eq("metadata->>local_user_id", localUserId)
      .order("id", { ascending: false })
      .limit(500);
    if (error) throw new Error(error.message);

    let updated = 0;
    for (const row of data || []) {
      const meta = (row?.metadata && typeof row.metadata === "object") ? row.metadata : {};
      const nextMeta = { ...meta, local_user_id: authUser.id, linked_from: localUserId };
      const r = await supabase.from("documents").update({ metadata: nextMeta }).eq("id", row.id);
      if (!r.error) updated++;
    }
    res.json({ ok: true, updated });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.get("/history", async (req, res) => {
  try {
    const limit = Math.min(200, Math.max(1, parseInt(String(req.query.limit || "50"), 10) || 50));
    if (!supabase) return res.json({ ok: true, messages: [] });
    const authUser = await getAuthUser(req);
    if (!authUser) return res.json({ ok: true, messages: [] });
    const userId = authUser.id;
    const conversationId = String(req.query.conversationId || "").trim();

    let q = supabase.from("chat_history").select("role,content,created_at").eq("user_id", userId).order("created_at", { ascending: true }).limit(limit);
    if (conversationId) q = q.eq("conversation_id", conversationId);
    let r = await q;
    if (r.error && String(r.error.message || "").includes("conversation_id")) {
      r = await supabase.from("chat_history").select("role,content,created_at").eq("user_id", userId).order("created_at", { ascending: true }).limit(limit);
    }
    if (r.error) throw new Error(r.error.message);

    const messages = (r.data || [])
      .filter((r) => r && (r.role === "user" || r.role === "assistant") && typeof r.content === "string")
      .map((r) => ({ role: r.role, content: r.content, created_at: r.created_at }));

    res.json({ ok: true, messages });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.get("/conversations", async (req, res) => {
  try {
    const limit = Math.min(50, Math.max(1, parseInt(String(req.query.limit || "30"), 10) || 30));
    if (!supabase) return res.json({ ok: true, conversations: [] });
    const authUser = await getAuthUser(req);
    if (!authUser) return res.status(401).json({ error: "login_required" });

    const userId = authUser.id;
    const r = await supabase
      .from("chat_history")
      .select("conversation_id,role,content,created_at")
      .eq("user_id", userId)
      .order("created_at", { ascending: false })
      .limit(800);

    if (r.error && String(r.error.message || "").includes("conversation_id")) {
      const r2 = await supabase
        .from("chat_history")
        .select("role,content,created_at")
        .eq("user_id", userId)
        .order("created_at", { ascending: false })
        .limit(200);
      if (r2.error) throw new Error(r2.error.message);
      const last = (r2.data || [])[0];
      const title = last?.content ? String(last.content).slice(0, 60) : "Histórico";
      const updated_at = last?.created_at || null;
      return res.json({ ok: true, conversations: [{ id: "default", title, updated_at }] });
    }

    if (r.error) throw new Error(r.error.message);

    const map = new Map();
    for (const row of r.data || []) {
      const cid = row.conversation_id || "default";
      if (!map.has(cid)) {
        const title = row.role === "user" ? String(row.content || "").trim() : "";
        map.set(cid, {
          id: String(cid),
          title: title || "Conversa",
          updated_at: row.created_at || null,
        });
      }
      if (map.size >= limit) break;
    }

    res.json({ ok: true, conversations: Array.from(map.values()) });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.post("/clear-history", async (req, res) => {
  try {
    if (!supabase) return res.json({ ok: true, deleted: 0 });
    const authUser = await getAuthUser(req);
    if (!authUser) return res.status(401).json({ error: "login_required" });
    const userId = authUser.id;
    const conversationId = String(req.body?.conversationId || "").trim();
    const all = Boolean(req.body?.all);

    let q = supabase.from("chat_history").delete({ count: "exact" }).eq("user_id", userId);
    if (!all && conversationId) q = q.eq("conversation_id", conversationId);

    let r = await q;
    if (r.error && String(r.error.message || "").includes("conversation_id")) {
      r = await supabase.from("chat_history").delete({ count: "exact" }).eq("user_id", userId);
    }
    if (r.error) throw new Error(r.error.message);
    res.json({ ok: true, deleted: r.count || 0 });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.post("/ingest", async (req, res) => {
  try {
    const { content, fileName, metadata } = req.body || {};
    const authUser = await getAuthUser(req);
    const userId = authUser?.id || (req.body?.userId || null);
    if (!content || typeof content !== "string" || content.trim() === "") return res.status(400).json({ error: "content é obrigatório" });

    const chunks = chunkText(content, env.chunkSize, env.chunkOverlap);
    const embeddings = await mapWithConcurrency(chunks, 4, (chunk) => embedText(chunk));
    const docs = chunks.map((chunk, i) => ({
      id: `${Date.now()}_${i}_${Math.random().toString(36).slice(2, 10)}`,
      content: chunk,
      embedding: embeddings[i],
      userId: userId || null,
      metadata: {
        ...(metadata && typeof metadata === "object" ? metadata : {}),
        fileName: fileName || metadata?.fileName || null,
        chunkIndex: i,
        totalChunks: chunks.length,
        timestamp: new Date().toISOString(),
      },
    }));

    await insertDocuments(docs);
    res.json({ ok: true, chunks: chunks.length });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.post("/ingest-file", upload.single("file"), async (req, res) => {
  try {
    const file = req.file;
    const authUser = await getAuthUser(req);
    const userId = authUser?.id || String(req.body?.userId || "").trim() || null;
    if (!file) return res.status(400).json({ error: "file é obrigatório" });

    const mime = String(file.mimetype || "").toLowerCase();
    const name = String(file.originalname || "arquivo");
    let extracted = "";

    if (mime === "text/plain" || name.toLowerCase().endsWith(".txt")) {
      extracted = file.buffer.toString("utf8");
    } else if (mime === "application/pdf" || name.toLowerCase().endsWith(".pdf")) {
      const parsed = await pdfParse(file.buffer);
      extracted = String(parsed?.text || "");
    } else if (mime.startsWith("image/")) {
      if (!hf) throw new Error("HUGGINGFACE_API_KEY não configurada");
      const out = await hf.imageToText({
        data: file.buffer,
        model: process.env.HF_IMAGE_TO_TEXT_MODEL || "microsoft/trocr-base-printed",
      });
      extracted = String(out?.generated_text || out?.generatedText || "");
    } else {
      return res.status(415).json({ error: `Tipo de arquivo não suportado: ${mime || name}` });
    }

    if (!extracted || extracted.trim() === "") return res.status(400).json({ error: "Não consegui extrair texto do arquivo" });

    const chunks = chunkText(extracted, env.chunkSize, env.chunkOverlap);
    const embeddings = await mapWithConcurrency(chunks, 4, (chunk) => embedText(chunk));
    const docs = chunks.map((chunk, i) => ({
      id: `${Date.now()}_${i}_${Math.random().toString(36).slice(2, 10)}`,
      content: chunk,
      embedding: embeddings[i],
      userId: userId || null,
      metadata: {
        fileName: name,
        mimeType: mime || null,
        chunkIndex: i,
        totalChunks: chunks.length,
        timestamp: new Date().toISOString(),
      },
    }));

    await insertDocuments(docs);
    res.json({ ok: true, fileName: name, chunks: chunks.length });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.post("/chat", async (req, res) => {
  try {
    const { message, history, userId, matchThreshold, matchCount, conversationId } = req.body || {};
    if (!message || typeof message !== "string" || message.trim() === "") return res.status(400).json({ error: "message é obrigatório" });

    const rawMessage = String(message).trim();
    const normalized = rawMessage.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    const authUser = await getAuthUser(req);
    const effectiveUserId = authUser?.id || "";
    const contextUserId = effectiveUserId || String(userId || "").trim();

    const saveTurn = async (answerText) => {
      if (!supabase || !effectiveUserId) return;
      try {
        const turnId = randomUUID();
        await saveChatHistoryRows([
          { user_id: effectiveUserId, role: "user", content: rawMessage, turn_id: turnId, conversation_id: conversationId || null },
          { user_id: effectiveUserId, role: "assistant", content: answerText, turn_id: turnId, conversation_id: conversationId || null },
        ]);
      } catch (_) {}
    };

    if (normalized === "/help" || normalized === "help") {
      const answer = buildHelpText();
      await saveTurn(answer);
      return res.json({ ok: true, answer, docs: [] });
    }

    if (normalized === "/date" || normalized === "date" || normalized.includes("que dia e hoje") || normalized.includes("que dia é hoje")) {
      const now = new Date();
      const answer = `Agora: ${now.toLocaleString("pt-BR", { timeZoneName: "short" })}`;
      await saveTurn(answer);
      return res.json({ ok: true, answer, docs: [] });
    }

    if (normalized.startsWith("/calc") || normalized.startsWith("calc ")) {
      const expr = rawMessage.replace(/^\/?calc\s*/i, "").trim();
      if (!expr) {
        const answer = "Use: /calc EXPRESSAO";
        await saveTurn(answer);
        return res.json({ ok: true, answer, docs: [] });
      }
      try {
        const result = evalCalc(expr);
        const answer = `Resultado: ${result}`;
        await saveTurn(answer);
        return res.json({ ok: true, answer, docs: [] });
      } catch (e) {
        const answer = `Erro na expressão: ${e?.message ? String(e.message) : String(e)}`;
        await saveTurn(answer);
        return res.json({ ok: true, answer, docs: [] });
      }
    }

    const isWebCmd = normalized.startsWith("/web") || normalized.startsWith("web ");
    const isWebHeuristic =
      normalized.startsWith("pesquise ") ||
      normalized.startsWith("procure ") ||
      normalized.startsWith("pesquisa web") ||
      normalized.startsWith("pesquise na web") ||
      normalized.startsWith("procure na web");
    if (isWebCmd || isWebHeuristic) {
      const q = isWebCmd ? rawMessage.replace(/^\/?web\s*/i, "").trim() : rawMessage.replace(/^pesquise( na web)?\s*/i, "").replace(/^procure( na web)?\s*/i, "").trim();
      if (!q) {
        const answer = "Use: /web CONSULTA";
        await saveTurn(answer);
        return res.json({ ok: true, answer, docs: [] });
      }
      const results = await webSearchDuckDuckGo(q).catch(() => []);
      if (!results.length) {
        const answer = "Não encontrei resultados suficientes na web para essa consulta.";
        await saveTurn(answer);
        return res.json({ ok: true, answer, docs: [] });
      }
      const webContext = results
        .map((r, i) => `(${i + 1}) ${r.title}\nURL: ${r.url}\nResumo: ${r.snippet}`)
        .join("\n-----------------------------\n");

      const system = {
        role: "system",
        content:
          "Você tem acesso a RESULTADOS WEB fornecidos pelo servidor. Responda usando apenas o que estiver nesses resultados. Cite as fontes colocando (URL) após as frases relevantes. Não use Markdown.",
      };
      const question = `RESULTADOS WEB:\n${webContext}\n\nPERGUNTA: ${q}`;
      const safeHistory = Array.isArray(history)
        ? history
            .filter((m) => m && typeof m === "object" && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
            .slice(-10)
        : [];
      const messages = [system, ...safeHistory, { role: "user", content: question }];
      const answer = formatAssistantText(await llm(messages));
      await saveTurn(answer);
      return res.json({ ok: true, answer, docs: [] });
    }

    const docRelated = isDocRelatedMessage(rawMessage);

    if (!docRelated && isTrivialMessage(message)) {
      const system = {
        role: "system",
        content:
          "Responda em 1–2 linhas no máximo. Seja direto e educado. Não use Markdown (sem **, __, ###, ```).",
      };
      const safeHistory = Array.isArray(history)
        ? history
            .filter((m) => m && typeof m === "object" && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
            .slice(-6)
        : [];
      const messages = [system, ...safeHistory, { role: "user", content: String(message) }];
      const answer = formatAssistantText(await llm(messages));
      await saveTurn(answer);
      return res.json({ ok: true, answer, docs: [] });
    }

    if (isPlanningOrNavigationMessage(rawMessage)) {
      const siteMap = buildSiteMapText();
      const curriculumText = buildCurriculumText();

      const extraContext = [
        "DADOS DO PORTAL (PÁGINAS):",
        siteMap,
        "",
        "GRADE CURRICULAR (DISCIPLINAS E PRÉ-REQUISITOS):",
        curriculumText,
      ].join("\n");

      const queryEmbedding = await embedText(message);
      let docs = [];
      try {
        docs = await matchDocuments(
          queryEmbedding,
          typeof matchThreshold === "number" ? matchThreshold : env.ragMatchThreshold,
          typeof matchCount === "number" ? matchCount : env.ragMatchCount,
          contextUserId || null,
        );
      } catch (_) {
        docs = [];
      }

      const context = [extraContext, docs.map((d) => d.content).join("\n\n")].filter(Boolean).join("\n\n-----------------------------\n\n");
      const prompt = buildPrompt({ context, question: message });
      const system = { role: "system", content: "Você é o Ágora IA. Priorize os dados do portal e os documentos do aluno." };
      const safeHistory = Array.isArray(history)
        ? history
            .filter((m) => m && typeof m === "object" && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
            .slice(-20)
        : [];
      const messages = [system, ...safeHistory, { role: "user", content: prompt }];
      const answer = formatAssistantText(await llm(messages));
      await saveTurn(answer);
      return res.json({ ok: true, answer, docs });
    }

    const queryEmbedding = await embedText(message);
    let docs = [];
    try {
      docs = await matchDocuments(
        queryEmbedding,
        typeof matchThreshold === "number" ? matchThreshold : env.ragMatchThreshold,
        typeof matchCount === "number" ? matchCount : env.ragMatchCount,
        contextUserId || null,
      );
    } catch (e) {
      const msg = e?.message ? String(e.message) : String(e);
      if (env.vectorStore === "supabase" && msg.includes("match_documents")) {
        return res.status(500).json({
          error:
            "Falta criar a função RPC match_documents no Supabase. Execute sql/supabase.sql no SQL Editor e depois aguarde o schema recarregar.",
          detail: msg,
        });
      }
      docs = [];
    }

    if (docRelated && (!docs || docs.length === 0) && supabase && contextUserId) {
      const recent = await fetchRecentDocumentsForUser(contextUserId, 10);
      if (recent.length) docs = recent;
    }

    const context = docs.map((d) => d.content).join("\n\n");
    const prompt = buildPrompt({ context, question: message });

    const system = { role: "system", content: "Você é um Assistente Acadêmico da UFCG. Use o contexto fornecido para responder." };
    const safeHistory = Array.isArray(history)
      ? history
          .filter((m) => m && typeof m === "object" && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
          .slice(-20)
      : [];
    const messages = [system, ...safeHistory, { role: "user", content: prompt }];

    const answer = formatAssistantText(await llm(messages));
    await saveTurn(answer);
    res.json({ ok: true, answer, docs });
  } catch (e) {
    res.status(500).json({ error: e.message || String(e) });
  }
});

app.listen(env.port, () => {
  console.log(`[agora-ia] http://localhost:${env.port}`);
});
