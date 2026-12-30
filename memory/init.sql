-- Ativa a extensão vetorial
CREATE EXTENSION IF NOT EXISTS vector;

-- Tabela de memórias semânticas (vetores)
CREATE TABLE IF NOT EXISTS memories (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) DEFAULT 'local:owner',
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    embedding vector(384),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Tabela de fatos do Grafo de Conhecimento (Bi-Temporal + Micro-Ontologia)
CREATE TABLE IF NOT EXISTS knowledge_triplets (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) DEFAULT 'local:owner',
    subject VARCHAR(255) NOT NULL,
    predicate VARCHAR(255) NOT NULL,
    object VARCHAR(255) NOT NULL,
    valid_from TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    valid_to TIMESTAMP WITH TIME ZONE NULL,
    confidence FLOAT DEFAULT 1.0,
    source VARCHAR(40) DEFAULT 'dialogue',
    raw_predicate VARCHAR(255) DEFAULT '',
    embedding vector(384),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_triplets_active ON knowledge_triplets(user_id, valid_to);
CREATE INDEX IF NOT EXISTS idx_triplets_tsv ON knowledge_triplets
USING gin (to_tsvector('portuguese', subject || ' ' || predicate || ' ' || object));
CREATE INDEX IF NOT EXISTS idx_triplets_embedding_hnsw ON knowledge_triplets
USING hnsw (embedding vector_cosine_ops);

-- Tabela de Perfis Psicológicos, Hábitos e Dinâmica Social
CREATE TABLE IF NOT EXISTS user_profiles (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL DEFAULT 'local:owner',
    category VARCHAR(50) NOT NULL,
    attribute VARCHAR(100) NOT NULL,
    description TEXT NOT NULL,
    confidence FLOAT DEFAULT 1.0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_user_profile_attr UNIQUE(user_id, category, attribute)
);

-- Tabela de Memórias Episódicas & Linha Autobiográfica Compartilhada
CREATE TABLE IF NOT EXISTS episodic_memories (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL DEFAULT 'local:owner',
    title VARCHAR(255) NOT NULL,
    summary TEXT NOT NULL,
    emotional_tone VARCHAR(50) DEFAULT 'neutro',
    key_topics JSONB DEFAULT '[]'::jsonb,
    occurred_on DATE DEFAULT CURRENT_DATE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Índices para busca rápida de perfil e memórias episódicas
CREATE INDEX IF NOT EXISTS idx_user_profiles_lookup ON user_profiles(user_id, category);
CREATE INDEX IF NOT EXISTS idx_episodic_memories_date ON episodic_memories(user_id, occurred_on DESC);

-- Tabela de estado do Worker de Memória e Consolidação
CREATE TABLE IF NOT EXISTS memory_worker_state (
    id VARCHAR(100) PRIMARY KEY,
    last_processed_id INT DEFAULT 0,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Índice HNSW de alta performance para busca por similaridade de cosseno
CREATE INDEX IF NOT EXISTS memories_embedding_idx 
ON memories 
USING hnsw (embedding vector_cosine_ops);

-- Índice GIN lexical em português para busca híbrida BM25/tsvector + RRF
CREATE INDEX IF NOT EXISTS idx_memories_tsv
ON memories
USING gin (to_tsvector('portuguese', content));

-- Tabela de Sessões de Atividade (Desktop Hyprland IPC + Mobile)
CREATE TABLE IF NOT EXISTS activity_sessions (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL DEFAULT 'local:owner',
    app_class VARCHAR(120) NOT NULL,
    window_title TEXT DEFAULT '',
    category VARCHAR(50) NOT NULL DEFAULT 'geral',
    project VARCHAR(120) DEFAULT '',
    source VARCHAR(30) DEFAULT 'desktop',
    started_at TIMESTAMP WITH TIME ZONE NOT NULL,
    ended_at TIMESTAMP WITH TIME ZONE NOT NULL,
    duration_seconds INT NOT NULL,
    is_productive BOOLEAN DEFAULT TRUE,
    metadata JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_activity_sessions_time ON activity_sessions(user_id, started_at DESC);

-- Tabela de Tarefas e Compromissos Acordados (TemporalStateLedger: Passado / Presente / Futuro)
CREATE TABLE IF NOT EXISTS task_ledger (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL DEFAULT 'local:owner',
    title VARCHAR(255) NOT NULL,
    status VARCHAR(30) NOT NULL DEFAULT 'todo',
    category VARCHAR(50) DEFAULT 'geral',
    project VARCHAR(120) DEFAULT '',
    due_at TIMESTAMP WITH TIME ZONE NULL,
    source VARCHAR(50) DEFAULT 'aigis',
    notes TEXT DEFAULT '',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP WITH TIME ZONE NULL
);

CREATE INDEX IF NOT EXISTS idx_task_ledger_status ON task_ledger(user_id, status, updated_at DESC);
