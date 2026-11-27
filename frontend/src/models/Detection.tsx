import { BoundingBox } from "./BoundingBox";

export interface Detection {
    class_id: number;
    class_name: string;
    confidence: number;
    bounding_box: BoundingBox;
}