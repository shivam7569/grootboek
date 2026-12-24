// One place that reads and validates every setting the TypeScript (product) side uses
// Why: a type in .env should fail loudly at start-up
// The Python (AI services) size has its own copy; each checks only what it read

import { z } from "zod";

export const ConfigSchema = z.object({
    DATABASE_URL: z.string().startsWith("postgresql://"),
    OLLAMA_URL: z.url().default("http://localhost:11434"),
    LLM_MODEL: z.string().min(1).default("qwen3.5:9b"),
    LLM_JUDGE_MODEL: z.string().min(1).default("gemma4:12b"),
    EMBED_MODEL: z.string().min(1).default("qwen3-embedding:0.6b"),
    AI_SERVICE_URL: z.url().default("http://127.0.0.1:8100"),
    AI_TOKEN: z.string().min(8).default("change-me-ai-service-token"),
    MLFLOW_TRACKING_URI: z.url().default("http://localhost:5000"),
    PHOENIX_URL: z.url().default("http://localhost:6006"),
    AIRFLOW_URL: z.url().default("http://localhost:8080"),
    API_PORT: z.coerce.number().int().positive().default(8000),
    API_TOKEN: z.string().min(8).default("change-me-accountant-token"),
    MCP_HTTP_PORT: z.coerce.number().int().positive().default(8765),
    MCP_TOKEN: z.string().min(8).default("change-me-mcp-token"),
    MCP_REVIEWER: z.string().default("gradghost").optional(),
    DATA_DIR: z.string().min(1).default("./data"),
});

export type Config = z.infer<typeof ConfigSchema>;

let cached: Config | undefined;

/* Returns the validated configuration. Exists with a readable message if .env is wrong */

export function config(): Config {
    if (cached) return cached;
    // Empty values in .env (for example MCP_REVIEWER=) arrive as ""
    const raw = Object.fromEntries(
        Object.entries(Deno.env.toObject()).filter(([, value]) => value !== ""),
    );
    const parsed = ConfigSchema.safeParse(raw);
    if (!parsed.success) {
        console.error("Invalid configuration. Check your .env file:");
        for (const issue of parsed.error.issues) {
            console.error(` ${issue.path.join(".")}: ${issue.message}`);
        }
        Deno.exit(1);
    }
    cached = parsed.data;
    return cached;
}
