import { BoundingBox } from "./BoundingBox";
import { LeopardSummary } from "./Leopard";

export interface ReidCandidate {
    leopard: LeopardSummary;
    similarity: number;
    image_path: string;
}

export interface ReidResult {
    matched: boolean;
    threshold: number;
    leopard: LeopardSummary | null;
    similarity: number | null;
    matched_image_path: string | null;
    candidates: ReidCandidate[];
}

export interface Detection {
    class_id: number;
    class_name: string;
    confidence: number;
    bounding_box: BoundingBox;
    reid?: ReidResult | null;
}
