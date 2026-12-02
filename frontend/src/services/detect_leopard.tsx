import { Detection } from "@/models/Detection";

export interface DetectLeopardRequest {
    image: File;
    threshold?: number;
    topK?: number;
}

export interface DetectLeopardResponse {
    filename: string | null;
    detections: Detection[];
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function detecctLeopard(
    data: DetectLeopardRequest
): Promise<DetectLeopardResponse> {
    const formData = new FormData();
    formData.append("image", data.image);

    const query = new URLSearchParams();
    if (typeof data.threshold === "number") {
        query.set("threshold", String(data.threshold));
    }
    if (typeof data.topK === "number") {
        query.set("top_k", String(data.topK));
    }

    const queryString = query.toString();
    const url = queryString
        ? `${API_URL}/leopard/detect?${queryString}`
        : `${API_URL}/leopard/detect`;

    let response: Response;
    try {
        response = await fetch(url, {
            method: "POST",
            body: formData,
        });
    } catch {
        throw new Error(
            "Não foi possível conectar ao servidor. Verifique se o backend está em execução."
        );
    }

    if (!response.ok) {
        const error = await response.json().catch(() => null);

        throw new Error(
            error?.detail || "Falha ao detectar e reidentificar leopardos."
        );
    }

    return response.json();
}
