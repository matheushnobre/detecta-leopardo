import { Detection } from "@/models/Detection";

export interface DetectLeopardRequest {
    image: File;
}

export interface DetectLeopardResponse {
    filename: string;
    detections: Detection[];
}

const API_URL = process.env.NEXT_PUBLIC_API_URL;

export async function detecctLeopard(
    data: DetectLeopardRequest
): Promise<DetectLeopardResponse> {
    
    const formData = new FormData();
    formData.append("image", data.image);

    console.log("formdata:", formData.get("image"));

    const response = await fetch(`${API_URL}/leopard/detect`, {
        method: "POST",
        body: formData,
    });

    if (!response.ok) {
        const error = await response.json().catch(() => null);
        
        throw new Error(
            error?.detail || "Failed to detect leopard"
        );
    }

    return response.json();
}