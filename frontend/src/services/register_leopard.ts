import { LeopardRegisterResponse } from "@/models/Leopard";

export interface RegisterLeopardRequest {
    code: string;
    name?: string;
    species?: string;
    image: File;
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

export async function registerLeopard(
    data: RegisterLeopardRequest
): Promise<LeopardRegisterResponse> {
    const formData = new FormData();
    formData.append("code", data.code.trim());

    if (data.name && data.name.trim()) {
        formData.append("name", data.name.trim());
    }

    if (data.species && data.species.trim()) {
        formData.append("species", data.species.trim());
    }

    formData.append("image", data.image);

    let response: Response;
    try {
        response = await fetch(`${API_URL}/leopard/register`, {
            method: "POST",
            body: formData,
        });
    } catch {
        throw new Error(
            "Não foi possível conectar ao servidor. Verifique se o backend está em execução."
        );
    }

    if (!response.ok) {
        const errorPayload = await response.json().catch(() => null);
        throw new Error(
            extractErrorMessage(errorPayload, "Erro ao cadastrar leopardo.")
        );
    }

    return response.json();
}
