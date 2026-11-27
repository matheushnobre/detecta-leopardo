"use client";

import { useEffect, useRef } from "react";
import { Detection } from "@/models/Detection";

interface DetectionCanvasProps {
    image: HTMLImageElement | null;
    detections: Detection[];
}

export default function DetectionCanvas({
    image,
    detections,
}: DetectionCanvasProps) {
    const canvasRef = useRef<HTMLCanvasElement>(null);

    useEffect(() => {
        const canvas = canvasRef.current;

        if (!canvas || !image) return;

        const ctx = canvas.getContext("2d");

        if (!ctx) return;

        const draw = () => {
            const rect = image.getBoundingClientRect();
            const dpr = window.devicePixelRatio || 1;

            canvas.width = rect.width * dpr;
            canvas.height = rect.height * dpr;

            canvas.style.width = `${rect.width}px`;
            canvas.style.height = `${rect.height}px`;

            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            ctx.clearRect(0, 0, rect.width, rect.height);

            const scaleX = rect.width / image.naturalWidth;
            const scaleY = rect.height / image.naturalHeight;

            detections.forEach((detection) => {
                const { x1, y1, x2, y2 } = detection.bounding_box;

                const x = x1 * scaleX;
                const y = y1 * scaleY;
                const width = (x2 - x1) * scaleX;
                const height = (y2 - y1) * scaleY;

                const label = `${detection.class_name} ${(detection.confidence * 100).toFixed(1)}%`;

                // Bounding box
                ctx.strokeStyle = "#22C55E";
                ctx.lineWidth = 3;
                ctx.strokeRect(x, y, width, height);

                // Fundo do rótulo
                ctx.font = "bold 13px Arial";

                const textWidth = ctx.measureText(label).width;
                const labelHeight = 24;

                ctx.fillStyle = "#22C55E";
                ctx.fillRect(
                    x,
                    Math.max(0, y - labelHeight),
                    textWidth + 12,
                    labelHeight
                );

                // Texto
                ctx.fillStyle = "#FFFFFF";
                ctx.fillText(
                    label,
                    x + 6,
                    Math.max(0, y - labelHeight) + 16
                );
            });
        };

        draw();

        const resizeObserver = new ResizeObserver(draw);
        resizeObserver.observe(image);

        return () => {
            resizeObserver.disconnect();
        };
    }, [image, detections]);

    if (!image) return null;

    return (
        <canvas
            ref={canvasRef}
            className="pointer-events-none absolute left-0 top-0"
        />
    );
}