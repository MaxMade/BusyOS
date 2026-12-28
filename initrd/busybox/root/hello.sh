#!/bin/sh

for name in "${@:-world}"; do
  echo "Hello, $name!"
done
