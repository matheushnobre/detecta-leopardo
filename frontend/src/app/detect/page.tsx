"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
    AlertCircle,
    CheckCircle2,
    HelpCircle,
    Image as ImageIcon,
    ImageOff,
    Loader2,
    PlusCircle,
    Search,
    SlidersHorizontal,
    Upload,
    X,
} from "lucide-react";

import DetectionCanvas from "@/components/detection/detectionCanvas";
import { Detection, ReidCandidate } from "@/models/Detection";
import { detecctLeopard } from "@/services/detect_leopard";
import { getLeopardImageUrl } from "@/services/list_leopards";

function CandidateThumbnail({
    imagePath,
    alt,
}: {
    imagePath: string | null | undefined;
    alt: string;
}) {
    const [failed, setFailed] = useState(false);
    const url = imagePath ? getLeopardImageUrl(imagePath) : "";

    if (!url || failed) {
        return (
            <div className="flex h-full w-full items-center justify-center bg-gray-100 text-gray-400">
                <ImageOff size={18} />
            </div>
        );
    }

    return (
        /* eslint-disable-next-line @next/next/no-img-element */
        <img
            src={url}
            alt={alt}
            onError={() => setFailed(true)}
            className="h-full w-full object-cover"
        />
    );
}

function CandidateRow({ candidate }: { candidate: ReidCandidate }) {
    const percentage = Math.round(candidate.similarity * 1000) / 10;

    return (
        <div className="flex items-center gap-3 rounded-lg border border-gray-200 bg-white p-2.5">
            <div className="h-12 w-12 shrink-0 overflow-hidden rounded-lg border border-gray-200">
                <CandidateThumbnail
                    imagePath={candidate.image_path}
                    alt={candidate.leopard.code}
                />
            </div>

            <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                    <p className="truncate text-sm font-semibold text-gray-900">
                        <span className="font-mono text-primary">
                            {candidate.leopard.code}
                        </span>
                        {candidate.leopard.name
                            ? ` — ${candidate.leopard.name}`
                            : ""}
                    </p>
                    <span className="shrink-0 text-xs font-bold text-gray-700">
                        {percentage.toFixed(1)}%
                    </span>
                </div>

                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-gray-100">
                    <div
                        className="h-full rounded-full bg-primary transition-all"
                        style={{
                            width: `${Math.max(0, Math.min(100, percentage))}%`,
                        }}
                    />
                </div>
            </div>
        </div>
    );
}

export default function Detect() {
    const [image, setImage] = useState<File | null>(null);
    const [preview, setPreview] = useState<string | null>(null);
    const [imageElement, setImageElement] =
        useState<HTMLImageElement | null>(null);

    const [thresholdPercent, setThresholdPercent] = useState(65);
    const [detections, setDetections] = useState<Detection[]>([]);
    const [hasAnalyzed, setHasAnalyzed] = useState(false);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        return () => {
            if (preview) {
                URL.revokeObjectURL(preview);
            }
        };
    }, [preview]);

    function handleImageUpload(event: React.ChangeEvent<HTMLInputElement>) {
        const file = event.target.files?.[0];

        if (!file) return;

        if (!file.type.startsWith("image/")) {
            setError("Selecione um arquivo de imagem válido.");
            return;
        }

        setImage(file);
        setPreview(URL.createObjectURL(file));
        setImageElement(null);
        setDetections([]);
        setHasAnalyzed(false);
        setError(null);
    }

    function removeImage() {
        setImage(null);
        setPreview(null);
        setImageElement(null);
        setDetections([]);
        setHasAnalyzed(false);
        setError(null);
    }

    async function handleAnalysis() {
        if (!image) return;

        setLoading(true);
        setError(null);
        setDetections([]);
        setHasAnalyzed(false);

        try {
            const result = await detecctLeopard({
                image,
                threshold: thresholdPercent / 100,
                topK: 3,
            });

            setDetections(result.detections);
            setHasAnalyzed(true);
        } catch (err) {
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
                            Envie uma imagem para detectar e reidentificar
                            leopardos cadastrados.
                        </p>
                    </div>

                    <div>
                        <h1 className="text-lg font-semibold">Enviar imagem</h1>
                        <p className="mt-1 text-sm text-gray-500">
                            Selecione uma imagem do seu dispositivo para detectar
                            leopardos e compará-los com o catálogo.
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
                                    {/* eslint-disable-next-line @next/next/no-img-element */}
                                    <img
                                        src={preview}
                                        alt="Imagem selecionada para análise"
                                        className="block h-auto max-h-96 w-auto max-w-full"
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
                                    type="button"
                                    onClick={removeImage}
                                    disabled={loading}
                                    className="absolute right-3 top-3 flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-white text-gray-700 shadow-md transition hover:bg-red-50 hover:text-red-500 disabled:cursor-not-allowed disabled:opacity-50"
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
                                        {(
                                            (image?.size || 0) /
                                            (1024 * 1024)
                                        ).toFixed(2)}{" "}
                                        MB
                                    </p>
                                </div>
                            </div>
                        </div>
                    )}

                    <div className="rounded-xl border border-gray-200 bg-gray-50 p-4">
                        <div className="flex items-center justify-between gap-4">
                            <label
                                htmlFor="reid-threshold"
                                className="flex items-center gap-2 text-sm font-semibold text-gray-700"
                            >
                                <SlidersHorizontal
                                    size={16}
                                    className="text-primary"
                                />
                                Limiar mínimo de similaridade (Re-ID)
                            </label>
                            <span className="rounded-md bg-white px-2.5 py-1 font-mono text-xs font-bold text-primary shadow-2xs">
                                {thresholdPercent}%
                            </span>
                        </div>

                        <input
                            id="reid-threshold"
                            type="range"
                            min={30}
                            max={95}
                            step={5}
                            disabled={loading}
                            value={thresholdPercent}
                            onChange={(e) =>
                                setThresholdPercent(Number(e.target.value))
                            }
                            className="mt-2 w-full accent-primary"
                        />

                        <p className="mt-1 text-xs text-gray-500">
                            Detecções com similaridade igual ou superior ao
                            limiar são associadas a um indivíduo cadastrado.
                        </p>
                    </div>

                    {error && (
                        <div
                            role="alert"
                            className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-red-700"
                        >
                            <AlertCircle size={20} className="mt-0.5 shrink-0" />
                            <p className="text-sm font-medium">{error}</p>
                        </div>
                    )}

                    {hasAnalyzed && detections.length === 0 && !error && (
                        <div className="rounded-xl border border-gray-200 bg-gray-50 p-4">
                            <p className="text-sm font-medium text-gray-700">
                                Nenhum leopardo foi detectado na imagem enviada.
                            </p>
                        </div>
                    )}

                    {detections.length > 0 && (
                        <div className="space-y-4">
                            <div className="rounded-lg bg-green-50 p-3.5">
                                <p className="text-sm font-semibold text-green-800">
                                    {detections.length}{" "}
                                    {detections.length === 1
                                        ? "leopardo detectado"
                                        : "leopardos detectados"}
                                    .
                                </p>
                            </div>

                            {detections.map((detection, index) => {
                                const reid = detection.reid;
                                const isIdentified = Boolean(
                                    reid?.matched && reid.leopard
                                );

                                return (
                                    <div
                                        key={`${index}-${detection.bounding_box.x1}-${detection.bounding_box.y1}`}
                                        className={`space-y-3 rounded-xl border p-4 ${
                                            isIdentified
                                                ? "border-green-200 bg-green-50/70"
                                                : "border-amber-200 bg-amber-50/70"
                                        }`}
                                    >
                                        <div className="flex flex-wrap items-center justify-between gap-2">
                                            <div className="flex items-center gap-2">
                                                {isIdentified ? (
                                                    <CheckCircle2
                                                        size={20}
                                                        className="text-green-600"
                                                    />
                                                ) : (
                                                    <HelpCircle
                                                        size={20}
                                                        className="text-amber-600"
                                                    />
                                                )}
                                                <span className="text-sm font-bold text-gray-900">
                                                    Detecção #{index + 1} —{" "}
                                                    {isIdentified
                                                        ? "Indivíduo identificado"
                                                        : "Indivíduo não identificado"}
                                                </span>
                                            </div>

                                            <span className="rounded-full bg-white px-2.5 py-0.5 text-xs font-semibold text-gray-700 shadow-2xs">
                                                Detecção:{" "}
                                                {(
                                                    detection.confidence * 100
                                                ).toFixed(1)}
                                                %
                                            </span>
                                        </div>

                                        {isIdentified && reid?.leopard ? (
                                            <div className="flex flex-col gap-3 rounded-xl border border-green-200 bg-white p-3 sm:flex-row sm:items-center">
                                                <div className="h-20 w-24 shrink-0 overflow-hidden rounded-lg border border-gray-200">
                                                    <CandidateThumbnail
                                                        imagePath={
                                                            reid.matched_image_path
                                                        }
                                                        alt={reid.leopard.code}
                                                    />
                                                </div>

                                                <div className="min-w-0 flex-1 space-y-1">
                                                    <div className="flex flex-wrap items-center gap-2">
                                                        <span className="rounded-md bg-primary px-2 py-0.5 font-mono text-xs font-semibold text-white">
                                                            {reid.leopard.code}
                                                        </span>
                                                        <span className="text-base font-bold text-gray-900">
                                                            {reid.leopard
                                                                .name ||
                                                                "Sem nome informado"}
                                                        </span>
                                                    </div>

                                                    <p className="text-xs italic text-gray-600">
                                                        {reid.leopard.species}
                                                    </p>

                                                    {typeof reid.similarity ===
                                                        "number" && (
                                                        <p className="text-sm font-semibold text-green-700">
                                                            Similaridade Re-ID:{" "}
                                                            {(
                                                                reid.similarity *
                                                                100
                                                            ).toFixed(1)}
                                                            %
                                                        </p>
                                                    )}
                                                </div>
                                            </div>
                                        ) : (
                                            <div className="flex flex-col gap-3 rounded-xl border border-amber-200 bg-white p-3 sm:flex-row sm:items-center sm:justify-between">
                                                <div className="space-y-0.5">
                                                    <p className="text-sm font-medium text-gray-800">
                                                        {reid &&
                                                        reid.candidates.length >
                                                            0
                                                            ? `Nenhum indivíduo atingiu o limiar de ${(
                                                                  reid.threshold *
                                                                  100
                                                              ).toFixed(0)}%.`
                                                            : "Ainda não há embeddings cadastrados para comparação."}
                                                    </p>
                                                    {reid &&
                                                        typeof reid.similarity ===
                                                            "number" && (
                                                            <p className="text-xs text-gray-500">
                                                                Maior
                                                                similaridade
                                                                encontrada:{" "}
                                                                {(
                                                                    reid.similarity *
                                                                    100
                                                                ).toFixed(1)}
                                                                %
                                                            </p>
                                                        )}
                                                </div>

                                                <Link
                                                    href="/add"
                                                    className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-primary px-3 py-2 text-xs font-semibold text-white transition hover:brightness-95"
                                                >
                                                    <PlusCircle size={14} />
                                                    Cadastrar leopardo
                                                </Link>
                                            </div>
                                        )}

                                        {reid && reid.candidates.length > 0 && (
                                            <div className="space-y-2 pt-1">
                                                <p className="text-xs font-semibold uppercase tracking-wide text-gray-600">
                                                    Candidatos mais próximos
                                                </p>
                                                <div className="grid grid-cols-1 gap-2">
                                                    {reid.candidates.map(
                                                        (candidate) => (
                                                            <CandidateRow
                                                                key={
                                                                    candidate
                                                                        .leopard
                                                                        .id
                                                                }
                                                                candidate={
                                                                    candidate
                                                                }
                                                            />
                                                        )
                                                    )}
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                );
                            })}
                        </div>
                    )}

                    <button
                        type="button"
                        onClick={handleAnalysis}
                        disabled={!image || loading}
                        className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-primary px-5 py-3 font-semibold text-white transition hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                        {loading ? (
                            <>
                                <Loader2 size={19} className="animate-spin" />
                                Analisando e reidentificando...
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
