import { LeopardListResponse } from "@/models/Leopard";

export interface ListLeopardsParams {
    search?: string;
    limit?: number;
    offset?: number;
    signal?: AbortSignal;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

function extractErrorMessage(payload: unknown, fallback: string): string {
    if (!payload || typeof payload !== "object") {
        return fallback;
    }

    const detail = (payload as { detail?: unknown }).detail;

    if (typeof detail === "string" && detail.trim()) {
        return detail;
    }

    if (Array.isArray(detail) && detail.length > 0) {
        const firstMessage = detail
            .map((item) =>
                item && typeof item === "object" && "msg" in item
                    ? String((item as { msg: unknown }).msg)
                    : ""
            )
            .filter(Boolean)
            .join("; ");

        if (firstMessage) {
            return firstMessage;
        }
    }

    return fallback;
}

export function getLeopardImageUrl(imagePath: string): string {
    const cleanPath = imagePath.replace(/^\/+/, "");
    if (!cleanPath) return "";
    return `${API_URL}/${cleanPath}`;
}

export async function listLeopards(
    params: ListLeopardsParams = {}
): Promise<LeopardListResponse> {
    const query = new URLSearchParams();

    if (params.search && params.search.trim()) {
        query.set("search", params.search.trim());
    }
    if (typeof params.limit === "number") {
        query.set("limit", String(params.limit));
    }
    if (typeof params.offset === "number") {
        query.set("offset", String(params.offset));
    }

    const queryString = query.toString();
    const url = queryString
        ? `${API_URL}/leopard?${queryString}`
        : `${API_URL}/leopard`;

    let response: Response;
    try {
        response = await fetch(url, {
            method: "GET",
            signal: params.signal,
            cache: "no-store",
        });
    } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
            throw error;
        }
        throw new Error(
            "Não foi possível conectar ao servidor. Verifique se o backend está em execução."
        );
    }

    if (!response.ok) {
        const errorPayload = await response.json().catch(() => null);
        throw new Error(
            extractErrorMessage(errorPayload, "Erro ao listar os leopardos.")
        );
    }

    return response.json();
}
