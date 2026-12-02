"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
    AlertCircle,
    CheckCircle2,
    Image as ImageIcon,
    Loader2,
    PlusCircle,
    RotateCcw,
    Upload,
    X,
} from "lucide-react";

import DetectionCanvas from "@/components/detection/detectionCanvas";
import { LeopardRegisterResponse } from "@/models/Leopard";
import { registerLeopard } from "@/services/register_leopard";

const DEFAULT_SPECIES = "Panthera pardus";

export default function Add() {
    const [code, setCode] = useState("");
    const [name, setName] = useState("");
    const [species, setSpecies] = useState(DEFAULT_SPECIES);

    const [image, setImage] = useState<File | null>(null);
    const [preview, setPreview] = useState<string | null>(null);
    const [imageElement, setImageElement] =
        useState<HTMLImageElement | null>(null);
    const [isDragging, setIsDragging] = useState(false);

    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [result, setResult] = useState<LeopardRegisterResponse | null>(null);

    const fileInputRef = useRef<HTMLInputElement>(null);

    useEffect(() => {
        return () => {
            if (preview) {
                URL.revokeObjectURL(preview);
            }
        };
    }, [preview]);

    function selectImageFile(file: File | undefined) {
        if (!file) return;

        if (!file.type.startsWith("image/")) {
            setError("Selecione um arquivo de imagem válido (PNG, JPG ou JPEG).");
            return;
        }

        if (file.size === 0) {
            setError("O arquivo de imagem selecionado está vazio.");
            return;
        }

        setImage(file);
        setPreview(URL.createObjectURL(file));
        setImageElement(null);
        setResult(null);
        setError(null);
    }

    function handleImageUpload(event: React.ChangeEvent<HTMLInputElement>) {
        selectImageFile(event.target.files?.[0]);
    }

    function handleDrop(event: React.DragEvent<HTMLLabelElement>) {
        event.preventDefault();
        setIsDragging(false);

        if (loading) return;
        selectImageFile(event.dataTransfer.files?.[0]);
    }

    function removeImage() {
        setImage(null);
        setPreview(null);
        setImageElement(null);
        setResult(null);
        setError(null);

        if (fileInputRef.current) {
            fileInputRef.current.value = "";
        }
    }

    function resetForm() {
        setCode("");
        setName("");
        setSpecies(DEFAULT_SPECIES);
        removeImage();
    }

    async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
        event.preventDefault();

        const trimmedCode = code.trim();
        const trimmedName = name.trim();
        const trimmedSpecies = species.trim() || DEFAULT_SPECIES;

        if (!trimmedCode) {
            setError("Informe o código identificador do leopardo.");
            return;
        }

        if (trimmedCode.length > 50) {
            setError("O código do leopardo deve ter no máximo 50 caracteres.");
            return;
        }

        if (trimmedName.length > 100) {
            setError("O nome do leopardo deve ter no máximo 100 caracteres.");
            return;
        }

        if (trimmedSpecies.length > 100) {
            setError("A espécie deve ter no máximo 100 caracteres.");
            return;
        }

        if (!image) {
            setError("Selecione uma imagem do leopardo para concluir o cadastro.");
            return;
        }

        setLoading(true);
        setError(null);
        setResult(null);

        try {
            const response = await registerLeopard({
                code: trimmedCode,
                name: trimmedName || undefined,
                species: trimmedSpecies,
                image,
            });

            setResult(response);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : "Erro ao cadastrar o leopardo."
            );
        } finally {
            setLoading(false);
        }
    }

    return (
        <main className="w-full bg-background p-6">
            <div className="mx-auto flex w-full max-w-3xl flex-col gap-8">
                <section className="space-y-6 rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
                    <div className="space-y-1">
                        <h1 className="text-xl font-bold text-gray-900">
                            Cadastrar leopardo
                        </h1>
                        <p className="text-sm text-gray-500">
                            Preencha os dados do animal e envie uma imagem contendo
                            apenas um leopardo para gerar a identificação.
                        </p>
                    </div>

                    <form onSubmit={handleSubmit} className="space-y-5" noValidate>
                        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                            <div className="space-y-1.5">
                                <label
                                    htmlFor="leopard-code"
                                    className="block text-sm font-semibold text-gray-700"
                                >
                                    Código <span className="text-red-500">*</span>
                                </label>
                                <input
                                    id="leopard-code"
                                    name="code"
                                    type="text"
                                    required
                                    maxLength={50}
                                    disabled={loading}
                                    value={code}
                                    onChange={(e) => {
                                        setCode(e.target.value);
                                        if (error) setError(null);
                                    }}
                                    placeholder="Ex: LEO-001"
                                    className="w-full rounded-xl border border-gray-300 bg-white px-3.5 py-2.5 text-sm text-gray-900 outline-none transition placeholder:text-gray-400 focus:border-primary focus:ring-2 focus:ring-primary/20 disabled:cursor-not-allowed disabled:bg-gray-50"
                                />
                                <p className="text-xs text-gray-500">
                                    Identificador único (máx. 50 caracteres).
                                </p>
                            </div>

                            <div className="space-y-1.5">
                                <label
                                    htmlFor="leopard-name"
                                    className="block text-sm font-semibold text-gray-700"
                                >
                                    Nome
                                </label>
                                <input
                                    id="leopard-name"
                                    name="name"
                                    type="text"
                                    maxLength={100}
                                    disabled={loading}
                                    value={name}
                                    onChange={(e) => {
                                        setName(e.target.value);
                                        if (error) setError(null);
                                    }}
                                    placeholder="Ex: Manchas (opcional)"
                                    className="w-full rounded-xl border border-gray-300 bg-white px-3.5 py-2.5 text-sm text-gray-900 outline-none transition placeholder:text-gray-400 focus:border-primary focus:ring-2 focus:ring-primary/20 disabled:cursor-not-allowed disabled:bg-gray-50"
                                />
                                <p className="text-xs text-gray-500">
                                    Campo opcional (máx. 100 caracteres).
                                </p>
                            </div>
                        </div>

                        <div className="space-y-1.5">
                            <label
                                htmlFor="leopard-species"
                                className="block text-sm font-semibold text-gray-700"
                            >
                                Espécie
                            </label>
                            <input
                                id="leopard-species"
                                name="species"
                                type="text"
                                maxLength={100}
                                disabled={loading}
                                value={species}
                                onChange={(e) => {
                                    setSpecies(e.target.value);
                                    if (error) setError(null);
                                }}
                                placeholder={DEFAULT_SPECIES}
                                className="w-full rounded-xl border border-gray-300 bg-white px-3.5 py-2.5 text-sm text-gray-900 outline-none transition placeholder:text-gray-400 focus:border-primary focus:ring-2 focus:ring-primary/20 disabled:cursor-not-allowed disabled:bg-gray-50"
                            />
                            <p className="text-xs text-gray-500">
                                Padrão: {DEFAULT_SPECIES}.
                            </p>
                        </div>

                        <div className="space-y-2">
                            <span className="block text-sm font-semibold text-gray-700">
                                Imagem do leopardo{" "}
                                <span className="text-red-500">*</span>
                            </span>

                            {!preview ? (
                                <label
                                    htmlFor="leopard-image-upload"
                                    onDragOver={(e) => {
                                        e.preventDefault();
                                        if (!loading) setIsDragging(true);
                                    }}
                                    onDragLeave={() => setIsDragging(false)}
                                    onDrop={handleDrop}
                                    className={`flex min-h-64 cursor-pointer flex-col items-center justify-center gap-4 rounded-xl border-2 border-dashed p-6 text-center transition ${
                                        isDragging
                                            ? "border-primary bg-primary/5"
                                            : "border-gray-300 bg-gray-50 hover:border-primary hover:bg-primary/5"
                                    }`}
                                >
                                    <div className="flex h-16 w-16 items-center justify-center rounded-full bg-primary/10 text-primary">
                                        <Upload size={30} />
                                    </div>

                                    <div className="space-y-1">
                                        <p className="font-semibold text-gray-700">
                                            Clique ou arraste uma imagem para enviar
                                        </p>
                                        <p className="text-sm text-gray-500">
                                            PNG, JPG ou JPEG (apenas 1 leopardo na foto)
                                        </p>
                                    </div>

                                    <span className="rounded-lg bg-primary px-5 py-2.5 text-sm font-semibold text-white">
                                        Selecionar arquivo
                                    </span>

                                    <input
                                        ref={fileInputRef}
                                        id="leopard-image-upload"
                                        type="file"
                                        accept="image/png,image/jpeg,image/webp"
                                        className="hidden"
                                        onChange={handleImageUpload}
                                    />
                                </label>
                            ) : (
                                <div className="space-y-3">
                                    <div className="relative flex justify-center overflow-hidden rounded-xl border border-gray-200 bg-gray-50 p-2">
                                        <div className="relative inline-block max-w-full">
                                            {/* eslint-disable-next-line @next/next/no-img-element */}
                                            <img
                                                src={preview}
                                                alt="Pré-visualização do leopardo para cadastro"
                                                className="block h-auto max-h-96 w-auto max-w-full"
                                                onLoad={(event) =>
                                                    setImageElement(event.currentTarget)
                                                }
                                            />

                                            <DetectionCanvas
                                                image={imageElement}
                                                detections={
                                                    result ? [result.detection] : []
                                                }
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
                                        <ImageIcon
                                            className="shrink-0 text-primary"
                                            size={22}
                                        />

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

                        {result && (
                            <div
                                role="status"
                                className="space-y-4 rounded-xl border border-green-200 bg-green-50 p-5 text-green-900"
                            >
                                <div className="flex items-center gap-2.5">
                                    <CheckCircle2
                                        size={22}
                                        className="shrink-0 text-green-600"
                                    />
                                    <h2 className="font-semibold text-green-800">
                                        Leopardo cadastrado com sucesso!
                                    </h2>
                                </div>

                                <dl className="grid grid-cols-1 gap-3 text-sm sm:grid-cols-2">
                                    <div>
                                        <dt className="text-xs font-medium text-green-700">
                                            Código
                                        </dt>
                                        <dd className="font-semibold">
                                            {result.leopard.code}
                                        </dd>
                                    </div>

                                    <div>
                                        <dt className="text-xs font-medium text-green-700">
                                            Nome
                                        </dt>
                                        <dd className="font-semibold">
                                            {result.leopard.name || "Não informado"}
                                        </dd>
                                    </div>

                                    <div>
                                        <dt className="text-xs font-medium text-green-700">
                                            Espécie
                                        </dt>
                                        <dd className="font-semibold">
                                            {result.leopard.species}
                                        </dd>
                                    </div>

                                    <div>
                                        <dt className="text-xs font-medium text-green-700">
                                            Confiança da detecção
                                        </dt>
                                        <dd className="font-semibold">
                                            {(
                                                result.detection.confidence * 100
                                            ).toFixed(1)}
                                            %
                                        </dd>
                                    </div>

                                    <div className="sm:col-span-2">
                                        <dt className="text-xs font-medium text-green-700">
                                            Embedding gerado
                                        </dt>
                                        <dd className="font-mono text-xs text-green-900">
                                            {result.embedding.model_name} (
                                            {result.embedding.model_version}) •{" "}
                                            {result.embedding.dimension} dimensões
                                        </dd>
                                    </div>
                                </dl>

                                <div className="flex flex-wrap gap-3 pt-1">
                                    <button
                                        type="button"
                                        onClick={resetForm}
                                        className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-green-700 px-4 py-2 text-sm font-semibold text-white transition hover:bg-green-800"
                                    >
                                        <RotateCcw size={16} />
                                        Cadastrar outro leopardo
                                    </button>

                                    <Link
                                        href="/detect"
                                        className="inline-flex items-center rounded-lg border border-green-300 bg-white px-4 py-2 text-sm font-semibold text-green-800 transition hover:bg-green-100"
                                    >
                                        Ir para detecção
                                    </Link>
                                </div>
                            </div>
                        )}

                        <button
                            type="submit"
                            disabled={!code.trim() || !image || loading}
                            className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-primary px-5 py-3 font-semibold text-white transition hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-40"
                        >
                            {loading ? (
                                <>
                                    <Loader2 size={19} className="animate-spin" />
                                    Cadastrando leopardo...
                                </>
                            ) : (
                                <>
                                    <PlusCircle size={19} />
                                    Cadastrar leopardo
                                </>
                            )}
                        </button>
                    </form>
                </section>
            </div>
        </main>
    );
}
