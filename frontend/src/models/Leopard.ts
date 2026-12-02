import { Detection } from "./Detection";

export interface LeopardSummary {
    id: string;
    code: string;
    name: string | null;
    species: string;
    created_at: string | null;
}

export interface LeopardImageSummary {
    id: string;
    leopard_id: string;
    image_path: string;
    created_at: string | null;
}

export interface EmbeddingSummary {
    id: string;
    image_id: string;
    model_name: string;
    model_version: string;
    dimension: number;
    created_at: string | null;
}

export interface LeopardRegisterResponse {
    leopard: LeopardSummary;
    image: LeopardImageSummary;
    embedding: EmbeddingSummary;
    detection: Detection;
}

export interface LeopardListItem extends LeopardSummary {
    image_count: number;
    images: LeopardImageSummary[];
}

export interface LeopardListResponse {
    total: number;
    items: LeopardListItem[];
}
