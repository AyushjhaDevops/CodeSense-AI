import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";

import App from "./App";

describe("CodeSense AI application", () => {
  it("renders the application title", () => {
    render(<App />);

    expect(
      screen.getByText("CodeSense AI")
    ).toBeInTheDocument();
  });

  it("renders the main heading", () => {
    render(<App />);

    expect(
      screen.getByText(/Search code by/i)
    ).toBeInTheDocument();
  });

  it("renders the three feature sections", () => {
    render(<App />);

    expect(
      screen.getByText("Natural Language")
    ).toBeInTheDocument();

    expect(
      screen.getByText("Custom Neural Model")
    ).toBeInTheDocument();

    expect(
      screen.getByText("Multi-language")
    ).toBeInTheDocument();
  });

  it("keeps search disabled during phase zero", () => {
    render(<App />);

    expect(
      screen.getByRole("button", { name: "Search" })
    ).toBeDisabled();
  });
});
