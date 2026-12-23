// Checks every service the project needs and says which module sets it up
// Run it any time something feels broken: deno task doctor

import pg from "pg";
import { config } from "../config.ts";

type Status = "PASS" | "WARN" | "FAIL";
let failures = 0;

function report(status: Status, message: string) {
    if (status === "FAIL") failures++;
    console.log(`   ${status.padEnd(4)}    ${message}`);
}

async function httpOk(url: string): Promise<boolean> {
    try {
        const res = await fetch(url, { signal: AbortSignal.timeout(3000) });
        await res.body?.cancel();
        return res.ok;
    } catch {
        return false;
    }
}

async function checkPostgres(url: string) {
    const client = new pg.Client({ connectionString: url, connectionTimeoutMillis: 3000 });
    try {
        await client.connect();
        const version = await client.query("SHOW server_version");
        report("PASS", `Postgres reachable (version ${version.rows[0].server_version})`);
        const ext = await client.query(
            "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'",
        );
        if (ext.rowCount === 0) report("FAIL", "pgvector is not available in this Postgres");
        else report("PASS", `pgvector available (version ${ext.rows[0].default_version})`);
    } catch (err) {
        report("FAIL", `Postgres not reachable: ${(err as Error).message}`);
    } finally {
        await client.end().catch(() => {});
    }
}

async function checkOllama(baseUrl: string, models: string[]) {
    try {
        const res = await fetch(`${baseUrl}/api/tags`, { signal: AbortSignal.timeout(3000) });
        const body = await res.json() as { models: { name: string }[] };
        report("PASS", `Ollama reachable at ${baseUrl}`);
        const installed = new Set(body.models.map((m) => m.name));
        for (const model of models) {
            const found = installed.has(model) || installed.has(`${model}:latest`);
            report(found ? "PASS" : "WARN", `model ${model} ${found ? "installed" : "missing"}`);
        }
    } catch {
        report("WARN", `Ollama not reachable at ${baseUrl}`);
    }
}

async function checkPython() {
    try {
        const out = await new Deno.Command("uv", {
            args: ["run", "python", "-m", "grootboek_py.config"],
            cwd: "py",
            stdout: "piped",
            stderr: "piped",
        }).output();
        const text = new TextDecoder().decode(out.success ? out.stdout : out.stderr).trim();
        const last = text.split("\n").at(-1)?.trim() ?? "";
        report(
            out.success ? "PASS" : "FAIL",
            out.success ? last : `Python settings: ${last}`,
        );
    } catch {
        report("FAIL", "uv is not installed or not on PATH");
    }
}

const cfg = config();
console.log("Grootboek Doctor");
const [major, minor] = Deno.version.deno.split(".").map(Number);
report(major === 2 && minor >= 9 ? "PASS" : "WARN", `Deno ${Deno.version.deno}`);
report("PASS", ".env parsed");
await checkPostgres(cfg.DATABASE_URL);
await checkPython();
await checkOllama(cfg.OLLAMA_URL, [cfg.LLM_MODEL, cfg.LLM_JUDGE_MODEL, cfg.EMBED_MODEL]);
report(
    (await httpOk(`${cfg.AI_SERVICE_URL}/health`)) ? "PASS" : "WARN",
    `AI Service at ${cfg.AI_SERVICE_URL}`,
);
report(
    (await httpOk(cfg.PHOENIX_URL)) ? "PASS" : "WARN",
    `Phoenix at ${cfg.PHOENIX_URL}`,
);
report(
    (await httpOk(`${cfg.MLFLOW_TRACKING_URI}/health`)) ? "PASS" : "WARN",
    `MLflow at ${cfg.MLFLOW_TRACKING_URI}`,
);
report(
    (await httpOk("http://localhost:8080/api/v2/monitor/health")) ? "PASS" : "WARN",
    "Airflow at http://localhost:8080",
);
console.log(failures === 0 ? "No failures." : `${failures} failure(s). Fix these first.`);
Deno.exit(failures === 0 ? 0 : 1);
