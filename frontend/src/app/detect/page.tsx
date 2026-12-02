"use client";

import { useState } from "react";
import { Upload, Image as ImageIcon, X, Search, Loader2 } from "lucide-react";

import { detecctLeopard } from "@/services/detect_leopard";
import { Detection } from "@/models/Detection";
import DetectionCanvas from "@/components/detection/detectionCanvas";

export default function Detect() {
    const [image, setImage] = useState<File | null>(null);
    const [preview, setPreview] = useState<string | null>(null);

    const [imageElement, setImageElement] =
        useState<HTMLImageElement | null>(null);

    const [detections, setDetections] = useState<Detection[]>([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    function handleImageUpload(event: React.ChangeEvent<HTMLInputElement>) {
        const file = event.target.files?.[0];

        if (!file) return;

        if (!file.type.startsWith("image/")) {
            alert("Selecione um arquivo de imagem válido.");
            return;
        }

        if (preview) URL.revokeObjectURL(preview);

        setImage(file);
        setPreview(URL.createObjectURL(file));
        setImageElement(null);
        setDetections([]);
        setError(null);
    }

    function removeImage() {
        if (preview) URL.revokeObjectURL(preview);

        setImage(null);
        setPreview(null);
        setImageElement(null);
        setDetections([]);
        setError(null);
    }

    async function handleAnalysis() {
        if (!image) return;

        setLoading(true);
        setError(null);
        setDetections([]);

        try {
            const result = await detecctLeopard({ image });

            setDetections(result.detections);

            console.log("Resultado da detecção:", result);

        } catch (err) {
            console.error("Erro na detecção:", err);

            setError(
                err instanceof Error
                    ? err.message
                    : "Erro ao analisar a imagem."
            );
        } finally {
            setLoading(false);
        }
    }

    return (
        <main className="w-full bg-background p-6">
            <div className="mx-auto flex w-full max-w-3xl flex-col gap-8">

                <section className="space-y-5 rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">

                    <div className="flex items-center justify-center">
                        <p className="text-sm font-bold">
                            Envie uma imagem para identificar e analisar a presença de leopardos.
                        </p>
                    </div>

                    <div>
                        <h2 className="text-lg font-semibold">
                            Enviar imagem
                        </h2>

                        <p className="mt-1 text-sm text-gray-500">
                            Selecione uma imagem do seu dispositivo para começar.
                        </p>
                    </div>

                    {!preview ? (
                        <label
                            htmlFor="image-upload"
                            className="flex min-h-72 cursor-pointer flex-col items-center justify-center gap-4 rounded-xl border-2 border-dashed border-gray-300 bg-gray-50 p-6 text-center transition hover:border-primary hover:bg-primary/5"
                        >
                            <div className="flex h-16 w-16 items-center justify-center rounded-full bg-primary/10 text-primary">
                                <Upload size={30} />
                            </div>

                            <div className="space-y-1">
                                <p className="font-semibold text-gray-700">
                                    Clique para selecionar uma imagem
                                </p>

                                <p className="text-sm text-gray-500">
                                    PNG, JPG ou JPEG
                                </p>
                            </div>

                            <span className="rounded-lg bg-primary px-5 py-2.5 text-sm font-semibold text-white">
                                Selecionar arquivo
                            </span>

                            <input
                                id="image-upload"
                                type="file"
                                accept="image/png,image/jpeg"
                                className="hidden"
                                onChange={handleImageUpload}
                            />
                        </label>
                    ) : (
                        <div className="space-y-4">

                            <div className="relative flex justify-center overflow-hidden rounded-xl border border-gray-200 bg-gray-50 p-2">

                                <div className="relative inline-block max-w-full">
                                    <img
                                        src={preview}
                                        alt="Imagem selecionada para análise"
                                        className="block max-h-96 max-w-full h-auto w-auto"
                                        onLoad={(event) =>
                                            setImageElement(event.currentTarget)
                                        }
                                    />

                                    <DetectionCanvas
                                        image={imageElement}
                                        detections={detections}
                                    />
                                </div>

                                <button
                                    onClick={removeImage}
                                    className="absolute right-3 top-3 flex h-9 w-9 items-center justify-center rounded-full bg-white text-gray-700 shadow-md transition hover:bg-red-50 hover:text-red-500 cursor-pointer"
                                    aria-label="Remover imagem"
                                >
                                    <X size={20} />
                                </button>

                            </div>

                            <div className="flex items-center gap-3 rounded-lg bg-gray-50 p-3">
                                <ImageIcon className="text-primary" size={22} />

                                <div className="min-w-0 flex-1">
                                    <p className="truncate text-sm font-semibold text-gray-700">
                                        {image?.name}
                                    </p>

                                    <p className="text-xs text-gray-500">
                                        {((image?.size || 0) / (1024 * 1024)).toFixed(2)} MB
                                    </p>
                                </div>
                            </div>

                            {detections.length > 0 && (
                                <div className="rounded-lg bg-green-50 p-4">
                                    <p className="font-semibold text-green-700">
                                        {detections.length} detecção(ões) encontrada(s).
                                    </p>
                                </div>
                            )}

                            {detections.length === 0 && !loading && !error && (
                                <div className="rounded-lg bg-gray-50 p-4">
                                    <p className="text-sm text-gray-600">
                                        Nenhuma análise realizada.
                                    </p>
                                </div>
                            )}

                            {error && (
                                <div className="rounded-lg bg-red-50 p-4">
                                    <p className="text-sm text-red-600">
                                        {error}
                                    </p>
                                </div>
                            )}

                        </div>
                    )}

                    <button
                        onClick={handleAnalysis}
                        disabled={!image || loading}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-primary px-5 py-3 font-semibold text-white transition hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
                    >
                        {loading ? (
                            <>
                                <Loader2 size={19} className="animate-spin" />
                                Analisando imagem...
                            </>
                        ) : (
                            <>
                                <Search size={19} />
                                Analisar imagem
                            </>
                        )}
                    </button>

                </section>

            </div>
        </main>
    );
}