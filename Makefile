.PHONY: build test lint fmt

build:
	go build -o howdy .

test:
	go test -race ./...

lint:
	go vet ./...
	go run honnef.co/go/tools/cmd/staticcheck@2026.2.2 ./...

fmt:
	gofmt -w .
